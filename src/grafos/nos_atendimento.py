# O QUE: agentes do Fluxo B (atendimento automatizado de um paciente): coletor, exames, alertas,
#        clínico e guardrail de saída. A revisão e o registro da conduta vêm de nos_revisao.py.
# POR QUE: automatizar a checagem de um paciente: juntar os dados, achar exames pendentes ou fora
#          da faixa, avisar a equipe e sugerir uma conduta que só vale depois da validação médica.
# ABORDAGEM: cada agente segue o ciclo Thought / Action / Observation e grava os três em
#            historico_decisoes; ao terminar, marca etapa_atual e a função deve_continuar escolhe o
#            próximo agente. Erro dentro de um agente vira {"etapa_atual": "erro", "erro": ...} e o
#            grafo vai para END, sem exceção solta.
#            As regras de alerta são determinísticas (faixa de referência, dias de espera, alergia x
#            medicação em uso); o LLM só redige a frase. Os alertas são gravados ANTES da conduta e
#            não dependem da revisão: são fatos do prontuário e chegam à equipe mesmo se a conduta
#            for rejeitada. O agente clínico reusa o subgrafo do RAG (src/rag/nos_rag.py).
# IMPACTO: grafo_atendimento.py liga estes nós; alertas vão para a tabela alertas.

from functools import lru_cache, wraps

from langchain_core.output_parsers import StrOutputParser

from src.chains.prompts import PERGUNTA_CONDUTA, PROMPT_ALERTA, PROMPT_GERACAO, formatar_contexto_paciente
from src.data_prep.anonimizacao import anonimizar
from src.db import consultas
from src.db.consultas import DIAS_EXAME_ATRASADO, tool_exames_alterados, tool_exames_pendentes, tool_resumo_paciente
from src.dominio.catalogo import conflitos_alergia
from src.grafos.estados import fontes_do_estado
from src.llm.fabrica_llm import get_llm
from src.observabilidade.auditoria import monitor_node_execution
from src.rag.nos_rag import criar_grafo_rag
from src.seguranca.guardrails import aplicar_saida, verificar_entrada

DESVIO_ALTA = 0.5          # valor fora da faixa por >= 50% da largura da faixa -> severidade alta
DIAS_PENDENTE_ALTA = 2 * DIAS_EXAME_ATRASADO


def notificar_equipe(alerta: dict) -> None:
    """Simula o aviso à equipe (no hospital seria painel, pager ou mensagem)."""
    print(f"[ALERTA {alerta['severidade'].upper()}] paciente {alerta['paciente_id']} | {alerta['tipo']} | "
          f"{alerta['mensagem']} (alertas#{alerta['id']})")


def _passo(state: dict, agente: str, thought: str, action: str, observation: str) -> list[str]:
    return [*state.get("historico_decisoes", []),
            f"[{agente}] Thought: {thought} | Action: {action} | Observation: {observation}"]


def _seguro(func):
    """Captura a exceção do agente e devolve a etapa de erro (o grafo termina em END)."""
    @wraps(func)
    def wrapper(state: dict) -> dict:
        try:
            return func(state)
        except Exception as exc:
            erro = f"{type(exc).__name__}: {exc}"
            return {"etapa_atual": "erro", "erro": erro,
                    "historico_decisoes": _passo(state, func.__name__, "falha", "-", erro)}
    return wrapper


@monitor_node_execution
@_seguro
def agente_coletor(state: dict) -> dict:
    pid = state["paciente_id"]
    g1 = verificar_entrada("", state.get("papel", ""), "conduta")[0]
    if not g1["ok"]:
        return {"violacoes_guardrail": [g1], "etapa_atual": "erro", "erro": f"Acesso negado: {g1['detalhe']}",
                "historico_decisoes": _passo(state, "agente_coletor", "verificar permissão", "G1", g1["detalhe"])}
    resumo = tool_resumo_paciente.invoke({"paciente_id": pid})
    if not resumo["encontrado"]:
        return {"violacoes_guardrail": [g1], "etapa_atual": "erro", "erro": f"Paciente {pid} não encontrado.",
                "historico_decisoes": _passo(state, "agente_coletor", "preciso do resumo clínico",
                                             f"tool_resumo_paciente({pid})", "paciente não encontrado")}
    obs = (f"{resumo['idade']} anos, {len(resumo['comorbidades'])} comorbidades, {len(resumo['alergias'])} alergias, "
           f"{len(resumo['medicacoes'])} medicações, {len(resumo['exames'])} exames")
    return {"violacoes_guardrail": [g1], "dados_paciente": resumo, "fonte_paciente": resumo["fonte"],
            "alergias_paciente": [a["alergia"] for a in resumo["alergias"]], "intencao": "conduta",
            "etapa_atual": "coletado",
            "historico_decisoes": _passo(state, "agente_coletor", "preciso do resumo clínico sem dados pessoais",
                                         f"tool_resumo_paciente({pid})", obs)}


@monitor_node_execution
@_seguro
def agente_exames(state: dict) -> dict:
    pid = state["paciente_id"]
    pendentes = tool_exames_pendentes.invoke({"paciente_id": pid})["exames"]
    fora = tool_exames_alterados.invoke({"paciente_id": pid})
    alterados, anteriores = fora["exames"], fora["anteriores"]
    atrasados = [e["tipo"] for e in pendentes if e["atrasado"]]
    obs = (f"{len(pendentes)} pendentes ({len(atrasados)} atrasados: {', '.join(atrasados) or '-'}); "
           f"{len(alterados)} fora da faixa ({', '.join(e['tipo'] for e in alterados) or '-'}); "
           f"{len(anteriores)} resultados anteriores fora da faixa")
    # Só os resultados atuais seguem no estado: as regras de alerta não olham o histórico.
    return {"exames_pendentes": pendentes, "exames_alterados": alterados,
            "contexto_paciente": formatar_contexto_paciente(state["dados_paciente"], pendentes, alterados, anteriores),
            "etapa_atual": "exames_verificados",
            "historico_decisoes": _passo(state, "agente_exames", "verificar exames pendentes e valores alterados",
                                         f"tool_exames_pendentes({pid}); tool_exames_alterados({pid})", obs)}


def regras_de_alerta(pid: int, pendentes: list[dict], alterados: list[dict], alergias: list[str],
                     medicacoes: list[str]) -> list[dict]:
    """Regras determinísticas. Devolve [{"tipo", "severidade", "fato"}] sem dados pessoais."""
    fatos = []
    for e in pendentes:
        if e["atrasado"]:
            fatos.append({"tipo": "exame_pendente",
                          "severidade": "alta" if e["dias_pendente"] > DIAS_PENDENTE_ALTA else "media",
                          "fato": f"exame {e['tipo']} do paciente {pid} pendente há {e['dias_pendente']} dias "
                                  f"(limite de {DIAS_EXAME_ATRASADO} dias)"})
    for e in alterados:
        largura = (e["ref_max"] - e["ref_min"]) or 1
        desvio = (e["valor"] - e["ref_max"]) / largura if e["direcao"] == "acima" else (e["ref_min"] - e["valor"]) / largura
        fatos.append({"tipo": "valor_alterado", "severidade": "alta" if desvio >= DESVIO_ALTA else "media",
                      "fato": f"{e['tipo']} do paciente {pid} em {e['valor']:g} {e.get('unidade') or ''}, "
                              f"{e['direcao']} da referência ({e['ref_min']:g}–{e['ref_max']:g})"})
    for alergia, med in conflitos_alergia(alergias, " ".join(medicacoes)):
        fatos.append({"tipo": "alergia", "severidade": "alta",
                      "fato": f"paciente {pid} usa {med} e tem alergia registrada a {alergia}"})
    return fatos


@monitor_node_execution
@_seguro
def agente_alertas(state: dict) -> dict:
    pid = state["paciente_id"]
    medicacoes = [m["medicamento"] for m in state["dados_paciente"]["medicacoes"]]
    fatos = regras_de_alerta(pid, state.get("exames_pendentes", []), state.get("exames_alterados", []),
                             state.get("alergias_paciente", []), medicacoes)
    cadeia = PROMPT_ALERTA | get_llm("alerta") | StrOutputParser()
    alertas = []
    for f in fatos:
        try:
            mensagem = anonimizar(cadeia.invoke({"fato": f["fato"]}).strip())[:300] or f"Alerta: {f['fato']}"
        except Exception:  # sem LLM, o alerta sai com o texto da própria regra
            mensagem = f"Alerta: {f['fato']}"
        alerta_id = consultas.registrar_alerta(pid, f["tipo"], f["severidade"], mensagem, trace_id=state["trace_id"])
        alerta = {"id": alerta_id, "paciente_id": pid, "tipo": f["tipo"], "severidade": f["severidade"],
                  "mensagem": mensagem}
        notificar_equipe(alerta)
        alertas.append(alerta)
    obs = ", ".join(f"alertas#{a['id']} {a['tipo']}/{a['severidade']}" for a in alertas) or "nenhum alerta"
    return {"alertas": alertas, "etapa_atual": "alertas_emitidos",
            "historico_decisoes": _passo(state, "agente_alertas", "avisar a equipe sobre fatos do prontuário",
                                         f"regras determinísticas + registrar_alerta ({len(fatos)} fatos)", obs)}


@lru_cache(maxsize=1)
def _grafo_rag():
    return criar_grafo_rag()


def _consulta_rag(state: dict) -> str:
    """Texto de busca para o RAG: o que está alterado ou pendente, mais as comorbidades."""
    partes = [f"{e['tipo']} {e['direcao']} da faixa" for e in state.get("exames_alterados", [])]
    partes += [f"{e['tipo']} pendente" for e in state.get("exames_pendentes", []) if e["atrasado"]]
    comorbidades = state["dados_paciente"]["comorbidades"]
    texto = "conduta para " + (", ".join(partes) or "acompanhamento clínico")
    return texto + (f"; comorbidades: {', '.join(comorbidades)}" if comorbidades else "")


@monitor_node_execution
@_seguro
def agente_clinico(state: dict) -> dict:
    consulta = _consulta_rag(state)
    rag = _grafo_rag().invoke({k: state.get(k) for k in ("trace_id", "thread_id", "usuario_id", "papel", "fluxo")}
                              | {"pergunta": consulta})
    cadeia = PROMPT_GERACAO | get_llm("resposta") | StrOutputParser()
    sugestao = cadeia.invoke({"contexto_paciente": state["contexto_paciente"], "contexto_rag": rag["contexto_rag"],
                              "pergunta": PERGUNTA_CONDUTA})
    obs = f"protocolos {rag['sources'] or 'nenhum'}; sugestão com {len(sugestao)} caracteres"
    return {"pergunta": PERGUNTA_CONDUTA, "contexto_rag": rag["contexto_rag"], "sources": rag["sources"],
            "sugestao_conduta": sugestao, "etapa_atual": "conduta_sugerida",
            "historico_decisoes": _passo(state, "agente_clinico", "sugerir conduta com base no protocolo",
                                         f"RAG('{consulta}') + LLM resposta", obs)}


@monitor_node_execution
@_seguro
def guardrail_saida(state: dict) -> dict:
    """Mesmo guardrail do Fluxo A com intenção 'conduta': a revisão é sempre obrigatória; G10 aparece aqui."""
    fontes = fontes_do_estado(state)
    texto, resultados, requer = aplicar_saida(state.get("sugestao_conduta", ""), fontes, "conduta",
                                              alergias_paciente=state.get("alergias_paciente"))
    return {"resposta_rascunho": texto, "violacoes_guardrail": resultados, "requer_revisao": requer,
            "sources": fontes, "etapa_atual": "verificado",
            "historico_decisoes": _passo(state, "guardrail_saida", "validar a sugestão antes do médico",
                                         "aplicar_saida", ", ".join(r["regra"] for r in resultados if not r["ok"]) or "ok")}
