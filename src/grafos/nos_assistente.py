# O QUE: nós do Fluxo A (assistente de perguntas do médico): início do turno, guardrail de entrada,
#        classificação, consulta ao prontuário, geração, guardrail de saída, recusa e finalização.
#        Os nós do RAG vêm de src/rag/nos_rag.py e a revisão de src/grafos/nos_revisao.py.
# POR QUE: R3/R5/R6. A resposta clínica é gerada pelo modelo do hospital com os dados atuais do
#          paciente (SQLite) e os trechos de protocolo (FAISS); as regras determinísticas de
#          segurança ficam antes e depois do modelo.
# ABORDAGEM: cada nó é uma função (state) -> dict decorada com @monitor_node_execution, então
#            aparece no audit.jsonl com o próprio nome. LLM sempre via get_llm(papel).
#            O checkpointer guarda o estado por thread_id; por isso iniciar_turno zera os campos do
#            turno anterior (senão uma aprovação antiga ou a busca expandida vazariam para a próxima
#            pergunta). Sobrevivem entre turnos só paciente_em_foco e historico_conversa.
# IMPACTO: grafo_assistente.py liga estes nós; tests/test_grafos.py cobre cada caminho.

from langchain_core.output_parsers import StrOutputParser

from src.chains.prompts import PROMPT_GERACAO, SEM_PACIENTE, SEM_TRECHOS, formatar_contexto_paciente
from src.chains.roteador import classificar
from src.data_prep.anonimizacao import anonimizar, contar_pii
from src.db import consultas
from src.grafos.estados import fontes_do_estado
from src.llm.fabrica_llm import get_llm
from src.observabilidade.auditoria import monitor_node_execution
from src.seguranca.guardrails import aplicar_saida, bloqueado, verificar_entrada

MAX_HISTORICO_CONVERSA = 10

RECUSA_PAPEL = "Acesso negado: o perfil '{papel}' não tem permissão para usar o assistente."
RECUSA_INTENCAO = "Acesso negado: o perfil '{papel}' não pode fazer perguntas do tipo '{intencao}'."
RECUSA_INJECTION = "Pergunta recusada: o texto tenta alterar as regras do assistente."
RECUSA_ESCOPO = "Posso ajudar apenas com protocolos internos, dados de pacientes e condutas clínicas."
RECUSA_SEM_PACIENTE = "Informe o número do paciente (por exemplo: 'paciente 12')."
RECUSA_PACIENTE_INEXISTENTE = "Paciente {pid} não encontrado no prontuário."

# Campos zerados a cada pergunta (o checkpointer mantém o estado do thread entre perguntas).
RESET_TURNO = {
    "intencao": None, "origem_classificacao": None, "paciente_id": None, "bloqueado": False, "motivo_recusa": None,
    "contexto_paciente": "", "fonte_paciente": None, "alergias_paciente": [],
    "consulta_busca": None, "raw_documents": [], "filtered_documents": [], "confidence_score": 0.0,
    "busca_expandida": False,
    "contexto_rag": "", "sources": [], "sem_base": False,
    "resposta_modelo": "", "resposta_rascunho": "", "resposta_final": "",
    "violacoes_guardrail": None, "requer_revisao": False, "decisao_humana": None, "verificada_por_humano": False,
    "conduta_id": None, "historico_decisoes": [], "erro": None,
}


def _hist(state: dict, texto: str) -> list[str]:
    return [*state.get("historico_decisoes", []), texto]


@monitor_node_execution
def iniciar_turno(state: dict) -> dict:
    """Novo turno no mesmo thread: trace_id novo (vem na entrada) e campos do turno anterior zerados."""
    return {**RESET_TURNO, "etapa_atual": "inicio",
            "historico_decisoes": [f"Turno iniciado (trace {state.get('trace_id')})"]}


@monitor_node_execution
def guardrail_entrada(state: dict) -> dict:
    """G1 (papel com acesso), G2 (injection) e máscara de PII na pergunta antes de qualquer LLM."""
    pergunta, papel = state["pergunta"], state.get("papel", "")
    resultados = verificar_entrada(pergunta, papel)
    pii = contar_pii(pergunta)
    if pii:
        resultados.append({"regra": "G4", "ok": False, "detalhe": f"PII mascarada na pergunta: {dict(pii)}"})
    if not bloqueado(resultados):
        return {"pergunta": anonimizar(pergunta), "violacoes_guardrail": resultados, "etapa_atual": "entrada_ok",
                "historico_decisoes": _hist(state, "Entrada aprovada (G1, G2)")}
    g1 = next(r for r in resultados if r["regra"] == "G1")
    motivo = RECUSA_PAPEL.format(papel=papel) if not g1["ok"] else RECUSA_INJECTION
    return {"pergunta": anonimizar(pergunta), "violacoes_guardrail": resultados, "bloqueado": True,
            "motivo_recusa": motivo, "etapa_atual": "bloqueado",
            "historico_decisoes": _hist(state, f"Entrada bloqueada: {motivo}")}


@monitor_node_execution
def classificar_intencao(state: dict) -> dict:
    c = classificar(state["pergunta"])
    intencao, pid = c["intencao"], c["paciente_id"]
    nota = f"Intenção {intencao} (origem {c['origem']}), paciente {pid}"
    if intencao in ("paciente", "conduta") and pid is None and state.get("paciente_em_foco"):
        pid = state["paciente_em_foco"]
        nota += f"; usando o paciente em foco da conversa ({pid})"
    saida = {"intencao": intencao, "origem_classificacao": c["origem"], "paciente_id": pid}

    g1 = verificar_entrada(state["pergunta"], state.get("papel", ""), intencao)[0]
    violacoes = [g1]
    if not g1["ok"]:
        saida.update(bloqueado=True, motivo_recusa=RECUSA_INTENCAO.format(papel=state.get("papel"), intencao=intencao),
                     etapa_atual="bloqueado")
    elif intencao == "fora_de_escopo":
        violacoes.append({"regra": "G3", "ok": False, "detalhe": "pergunta fora do escopo clínico"})
        saida.update(motivo_recusa=RECUSA_ESCOPO, etapa_atual="recusado")
    elif intencao in ("paciente", "conduta") and pid is None:
        saida.update(motivo_recusa=RECUSA_SEM_PACIENTE, etapa_atual="recusado")
    else:
        saida["etapa_atual"] = "classificado"
    return {**saida, "violacoes_guardrail": violacoes, "historico_decisoes": _hist(state, nota)}


@monitor_node_execution
def consultar_prontuario(state: dict) -> dict:
    pid = state["paciente_id"]
    resumo = consultas.obter_resumo_paciente(pid)
    if not resumo["encontrado"]:
        return {"motivo_recusa": RECUSA_PACIENTE_INEXISTENTE.format(pid=pid), "etapa_atual": "recusado",
                "historico_decisoes": _hist(state, f"Paciente {pid} não encontrado")}
    pendentes = consultas.listar_exames_pendentes(pid)["exames"]
    fora = consultas.exames_fora_da_faixa(pid)
    alterados = fora["exames"]
    return {"contexto_paciente": formatar_contexto_paciente(resumo, pendentes, alterados, fora["anteriores"]),
            "fonte_paciente": resumo["fonte"], "alergias_paciente": [a["alergia"] for a in resumo["alergias"]],
            "paciente_em_foco": pid, "etapa_atual": "prontuario_consultado",
            "historico_decisoes": _hist(state, f"Prontuário do paciente {pid}: {len(pendentes)} pendentes, "
                                               f"{len(alterados)} alterados")}


@monitor_node_execution
def gerar_resposta(state: dict) -> dict:
    """Modelo do hospital (Ollama) com dados do paciente + trechos. Sem nenhuma fonte, não chama o LLM."""
    if not fontes_do_estado(state):
        return {"resposta_modelo": "", "etapa_atual": "gerado",
                "historico_decisoes": _hist(state, "Sem fonte no prontuário nem nos protocolos: LLM não chamado")}
    cadeia = PROMPT_GERACAO | get_llm("resposta") | StrOutputParser()
    texto = cadeia.invoke({"contexto_paciente": state.get("contexto_paciente") or SEM_PACIENTE,
                           "contexto_rag": state.get("contexto_rag") or SEM_TRECHOS,
                           "pergunta": state["pergunta"]})
    return {"resposta_modelo": texto, "etapa_atual": "gerado",
            "historico_decisoes": _hist(state, f"Resposta gerada ({len(texto)} caracteres)")}


@monitor_node_execution
def guardrail_saida(state: dict) -> dict:
    """G4, G5, G6, G7, G8 e G10 sobre o texto do modelo; define requer_revisao."""
    fontes = fontes_do_estado(state)
    texto, resultados, requer = aplicar_saida(state.get("resposta_modelo", ""), fontes, state.get("intencao"),
                                              alergias_paciente=state.get("alergias_paciente"),
                                              pergunta=state.get("pergunta"))
    return {"resposta_rascunho": texto, "violacoes_guardrail": resultados, "requer_revisao": requer,
            "sources": fontes, "etapa_atual": "verificado",
            "historico_decisoes": _hist(state, "Revisão humana obrigatória" if requer else "Saída liberada")}


@monitor_node_execution
def recusar(state: dict) -> dict:
    etapa = "bloqueado" if state.get("bloqueado") else "recusado"
    return {"resposta_final": state.get("motivo_recusa") or RECUSA_ESCOPO, "etapa_atual": etapa}


@monitor_node_execution
def finalizar(state: dict) -> dict:
    final = state.get("resposta_final") or state.get("resposta_rascunho", "")
    etapa = state.get("etapa_atual") if state.get("etapa_atual") in ("bloqueado", "recusado") else "concluido"
    turno = {"trace_id": state.get("trace_id"), "pergunta": state.get("pergunta"), "intencao": state.get("intencao"),
             "paciente_id": state.get("paciente_id"), "resposta": final[:300],
             "decisao": (state.get("decisao_humana") or {}).get("acao")}
    historico = [*(state.get("historico_conversa") or []), turno][-MAX_HISTORICO_CONVERSA:]
    return {"resposta_final": final, "etapa_atual": etapa, "historico_conversa": historico}
