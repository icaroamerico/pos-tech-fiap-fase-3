# O QUE: nós compartilhados pelos dois grafos depois da pausa: revisao_humana (aplica a decisão do
#        médico) e registrar_conduta (grava a decisão na tabela condutas).
# POR QUE: G9 — toda resposta que passou por revisão deixa registro de quem decidiu, quando, o que
#          foi entregue e, na rejeição, o motivo. Os dois fluxos seguem a mesma semântica.
# ABORDAGEM: o grafo é compilado com interrupt_before=["revisao_humana"]. A aplicação grava
#            {"decisao_humana", "verificada_por_humano": True} com update_state e retoma com
#            invoke(None); só então este nó roda. As regras ficam em src/seguranca/revisao_humana.py.
# IMPACTO: grafo_assistente.py liga revisao_humana -> registrar_conduta -> finalizar;
#          grafo_atendimento.py liga revisao_humana -> registrar_conduta -> END.

from src.db import consultas
from src.grafos.estados import fontes_do_estado
from src.observabilidade.auditoria import monitor_node_execution
from src.seguranca.revisao_humana import aplicar_decisao, validar_decisao


@monitor_node_execution
def revisao_humana(state: dict) -> dict:
    if not state.get("verificada_por_humano"):
        raise ValueError("Retomada sem revisão humana registrada (verificada_por_humano=False).")
    decisao = state.get("decisao_humana")
    revisor = validar_decisao(decisao)
    r = aplicar_decisao(decisao, revisor, state.get("resposta_rascunho", ""), fontes_do_estado(state),
                        state.get("intencao"), state.get("alergias_paciente"))
    historico = [*state.get("historico_decisoes", []),
                 f"Revisão humana: {decisao['acao']} por usuário {revisor['id']} em {decisao.get('em', '-')}"]
    return {"resposta_final": r["resposta_final"], "violacoes_guardrail": r["resultados"],
            "decisao_humana": decisao, "historico_decisoes": historico, "etapa_atual": "revisado"}


@monitor_node_execution
def registrar_conduta(state: dict) -> dict:
    decisao = state["decisao_humana"]
    entregue = None if decisao["acao"] == "rejeitar" else state.get("resposta_final")
    conduta_id = consultas.registrar_conduta(
        paciente_id=state.get("paciente_id"), trace_id=state["trace_id"], sugestao=state.get("resposta_rascunho", ""),
        decisao=decisao["acao"], texto_final=entregue, revisor_id=decisao["revisor_id"], motivo=decisao.get("motivo"))
    return {"conduta_id": conduta_id, "etapa_atual": "concluido",
            "historico_decisoes": [*state.get("historico_decisoes", []), f"Conduta registrada (condutas#{conduta_id})"]}
