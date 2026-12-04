# O QUE: Fluxo B, o atendimento automatizado de um paciente. Agentes em sequência (coletor ->
#        exames -> alertas -> clínico -> guardrail -> revisão humana -> registro da conduta).
# POR QUE: R10 (fluxos automatizados com LangGraph) e R6: a conduta sugerida só é registrada como
#          entregue depois da decisão do médico; os alertas não esperam essa decisão.
# ABORDAGEM: cada agente marca etapa_atual ao terminar e deve_continuar() mapeia a etapa para o
#            próximo nó; etapa "erro" (ou chave erro preenchida) leva direto a END.
#            compile(checkpointer=MemorySaver(), interrupt_before=["revisao_humana"]).
#            Cada atendimento usa um thread próprio (não há conversa a lembrar).
# IMPACTO: src/app/cli.py (modo "atendimento <paciente_id>") usa iniciar_atendimento/decidir.

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph

from src.grafos.estados import EstadoAtendimento
from src.grafos.execucao import executar, retomar_com_decisao
from src.grafos.nos_atendimento import (agente_alertas, agente_clinico, agente_coletor, agente_exames,
                                        guardrail_saida)
from src.grafos.nos_revisao import registrar_conduta, revisao_humana
from src.observabilidade.auditoria import iniciar_trace, novo_trace_id

FLUXO = "atendimento"
NOS = (agente_coletor, agente_exames, agente_alertas, agente_clinico, guardrail_saida, revisao_humana,
       registrar_conduta)

# etapa_atual gravada pelo nó -> próximo nó
PROXIMO = {
    "coletado": "agente_exames",
    "exames_verificados": "agente_alertas",
    "alertas_emitidos": "agente_clinico",
    "conduta_sugerida": "guardrail_saida",
    "verificado": "revisao_humana",
    "revisado": "registrar_conduta",
}


def deve_continuar(state: dict) -> str:
    if state.get("erro") or state.get("etapa_atual") == "erro":
        return END
    return PROXIMO.get(state.get("etapa_atual"), END)


def criar_grafo_atendimento(checkpointer=None):
    g = StateGraph(EstadoAtendimento)
    for no in NOS:
        g.add_node(no.__name__, no)
    g.set_entry_point("agente_coletor")
    # Cada nó só pode seguir para o próximo da sequência ou terminar (lista explícita para o desenho).
    for atual, seguinte in zip(NOS, NOS[1:]):
        g.add_conditional_edges(atual.__name__, deve_continuar, [seguinte.__name__, END])
    g.add_edge("registrar_conduta", END)
    return g.compile(checkpointer=checkpointer or MemorySaver(), interrupt_before=["revisao_humana"],
                     name="fluxo_b_atendimento")


def iniciar_atendimento(app, paciente_id: int, *, usuario: dict) -> dict:
    trace_id = novo_trace_id()
    thread_id = f"atendimento-{paciente_id}-{trace_id}"
    iniciar_trace(trace_id, thread_id=thread_id, usuario_id=usuario["id"], papel=usuario["papel"], fluxo=FLUXO,
                  origem_input="atendimento", pergunta=f"atendimento automatizado do paciente {paciente_id}",
                  paciente_id=paciente_id)
    entrada = {"trace_id": trace_id, "thread_id": thread_id, "usuario_id": usuario["id"], "papel": usuario["papel"],
               "fluxo": FLUXO, "paciente_id": paciente_id, "historico_decisoes": [], "violacoes_guardrail": None,
               "etapa_atual": "inicio", "erro": None}
    return executar(app, entrada, thread_id=thread_id, trace_id=trace_id)


def decidir(app, *, thread_id: str, acao: str, revisor_id: int, texto: str | None = None,
            motivo: str | None = None) -> dict:
    return retomar_com_decisao(app, thread_id=thread_id, acao=acao, revisor_id=revisor_id, texto=texto, motivo=motivo)


def desenhar(app=None) -> str:
    return (app or criar_grafo_atendimento()).get_graph().draw_ascii()
