# O QUE: regras da revisão humana (G9): valida a decisão do médico e calcula a resposta final para
#        aprovar, editar ou rejeitar uma sugestão.
# POR QUE: nenhuma conduta sai do sistema sem um médico validar. A decisão precisa ser verificada
#          ANTES de retomar o grafo: se o nó falhasse depois do update_state, o trace seria fechado
#          como erro com o thread ainda parado na revisão.
# ABORDAGEM: funções puras, sem LangGraph, usadas por src/grafos/execucao.py (validação antes de
#            retomar) e por src/grafos/nos_revisao.py (aplicação dentro do nó).
#            Aprovar entrega o rascunho já verificado. Editar passa o texto do médico de novo pelo
#            guardrail de saída (PII, palavra proibida, fontes do estado, disclaimer) e marca o autor.
#            Rejeitar não entrega nenhuma conduta; o motivo vai só para o banco e o log.
# IMPACTO: os dois grafos (assistente e atendimento) usam as mesmas regras.

from src.chains.prompts import DISCLAIMER
from src.db.consultas import obter_usuario
from src.seguranca.guardrails import aplicar_saida

ACOES = ("aprovar", "editar", "rejeitar")
MENSAGEM_REJEITADA = "Sugestão rejeitada pelo médico responsável."


def validar_decisao(decisao: dict | None) -> dict:
    """Confere ação, texto da edição e revisor (precisa existir e ser médico). Devolve o revisor."""
    if not decisao:
        raise ValueError("Revisão humana não registrada.")
    acao = decisao.get("acao")
    if acao not in ACOES:
        raise ValueError(f"Ação inválida: {acao!r}. Use uma de {ACOES}.")
    if acao == "editar" and not (decisao.get("texto") or "").strip():
        raise ValueError("Edição sem texto.")
    revisor = obter_usuario(decisao.get("revisor_id")) if decisao.get("revisor_id") is not None else None
    if revisor is None:
        raise ValueError(f"Revisor {decisao.get('revisor_id')!r} não encontrado.")
    if revisor["papel"] != "medico":
        raise PermissionError(f"Só médico pode revisar; o usuário {revisor['id']} é '{revisor['papel']}'.")
    return revisor


def aplicar_decisao(decisao: dict, revisor: dict, rascunho: str, fontes: list[str], intencao: str | None,
                    alergias: list[str] | None = None) -> dict:
    """Devolve {"resposta_final", "texto_conduta", "resultados"}.

    texto_conduta é o que fica registrado como conduta entregue (None na rejeição);
    resultados são os guardrails reaplicados ao texto editado (vazio nos outros casos).
    """
    acao = decisao["acao"]
    if acao == "aprovar":
        return {"resposta_final": rascunho, "texto_conduta": rascunho, "resultados": []}
    if acao == "rejeitar":
        return {"resposta_final": MENSAGEM_REJEITADA, "texto_conduta": None, "resultados": []}
    # editar: o médico pode ter partido do rascunho exibido, que já traz disclaimer e "Fontes:".
    texto = decisao["texto"].replace(DISCLAIMER, "").strip()
    verificado, resultados, _ = aplicar_saida(texto, fontes, intencao, alergias_paciente=alergias)
    final = f"{verificado}\n\nEditado por {revisor['nome']} (usuário {revisor['id']})."
    return {"resposta_final": final, "texto_conduta": final, "resultados": resultados}
