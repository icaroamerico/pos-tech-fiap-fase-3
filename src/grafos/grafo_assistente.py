# O QUE: Fluxo A, o assistente que responde perguntas do médico. Monta o StateGraph, compila com
#        memória por thread_id e pausa antes da revisão humana; expõe perguntar() e decidir().
# POR QUE: R3/R5/R6/R10. Um único caminho para toda pergunta: guardrail de entrada -> classificação
#          -> prontuário e/ou protocolos -> modelo do hospital -> guardrail de saída -> revisão
#          humana quando houver conduta, dose, posologia ou conflito com alergia.
# ABORDAGEM: StateGraph(EstadoAssistente) com set_entry_point, add_conditional_edges e END;
#            compile(checkpointer=MemorySaver(), interrupt_before=["revisao_humana"]).
#            Os nós do RAG são os mesmos de src/rag/nos_rag.py. A aresta da revisão olha
#            requer_revisao (G6/G10), nunca só a intenção: uma resposta de "protocolo" com dose
#            também para no médico.
# IMPACTO: src/app/cli.py usa perguntar/decidir; desenhar() gera os diagramas de docs/diagramas/langgraph/.

from uuid import uuid4

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph

from src.chains.roteador import rotear_entrada, rotear_intencao, rotear_pos_prontuario, rotear_revisao
from src.grafos.estados import EstadoAssistente
from src.grafos.execucao import executar, pausado, retomar_com_decisao
from src.grafos.nos_assistente import (classificar_intencao, consultar_prontuario, finalizar, gerar_resposta,
                                       guardrail_entrada, guardrail_saida, iniciar_turno, recusar)
from src.grafos.nos_revisao import registrar_conduta, revisao_humana
from src.observabilidade.auditoria import iniciar_trace, novo_trace_id
from src.rag.nos_rag import (confidence_router, expand_search, fallback, filter_and_rank, generate_context,
                             retrieve_documents)

FLUXO = "assistente"
NOS = (iniciar_turno, guardrail_entrada, classificar_intencao, consultar_prontuario, retrieve_documents,
       filter_and_rank, expand_search, generate_context, fallback, gerar_resposta, guardrail_saida,
       revisao_humana, registrar_conduta, recusar, finalizar)


def criar_grafo_assistente(checkpointer=None):
    g = StateGraph(EstadoAssistente)
    for no in NOS:
        g.add_node(no.__name__, no)
    g.set_entry_point("iniciar_turno")
    g.add_edge("iniciar_turno", "guardrail_entrada")
    g.add_conditional_edges("guardrail_entrada", rotear_entrada, ["classificar_intencao", "recusar"])
    g.add_conditional_edges("classificar_intencao", rotear_intencao,
                            ["retrieve_documents", "consultar_prontuario", "recusar"])
    g.add_conditional_edges("consultar_prontuario", rotear_pos_prontuario,
                            ["retrieve_documents", "gerar_resposta", "recusar"])
    g.add_edge("retrieve_documents", "filter_and_rank")
    g.add_conditional_edges("filter_and_rank", confidence_router, ["generate_context", "expand_search", "fallback"])
    g.add_edge("expand_search", "retrieve_documents")
    g.add_edge("generate_context", "gerar_resposta")
    g.add_edge("fallback", "gerar_resposta")
    g.add_edge("gerar_resposta", "guardrail_saida")
    g.add_conditional_edges("guardrail_saida", rotear_revisao, ["revisao_humana", "finalizar"])
    g.add_edge("revisao_humana", "registrar_conduta")
    g.add_edge("registrar_conduta", "finalizar")
    g.add_edge("recusar", "finalizar")
    g.add_edge("finalizar", END)
    return g.compile(checkpointer=checkpointer or MemorySaver(), interrupt_before=["revisao_humana"],
                     name="fluxo_a_assistente")


def novo_thread(usuario_id: int) -> str:
    return f"assistente-{usuario_id}-{uuid4().hex[:8]}"


def perguntar(app, pergunta: str, *, usuario: dict, thread_id: str, origem_input: str = "cli") -> dict:
    """Uma pergunta = um trace novo no mesmo thread. Devolve o estado final ou pausado (chave "pausado")."""
    if pausado(app, thread_id):
        raise RuntimeError("Há uma revisão pendente neste thread; registre a decisão antes de perguntar de novo.")
    trace_id = novo_trace_id()
    iniciar_trace(trace_id, thread_id=thread_id, usuario_id=usuario["id"], papel=usuario["papel"], fluxo=FLUXO,
                  origem_input=origem_input, pergunta=pergunta)
    entrada = {"trace_id": trace_id, "thread_id": thread_id, "usuario_id": usuario["id"], "papel": usuario["papel"],
               "fluxo": FLUXO, "pergunta": pergunta}
    return executar(app, entrada, thread_id=thread_id, trace_id=trace_id)


def decidir(app, *, thread_id: str, acao: str, revisor_id: int, texto: str | None = None,
            motivo: str | None = None) -> dict:
    return retomar_com_decisao(app, thread_id=thread_id, acao=acao, revisor_id=revisor_id, texto=texto, motivo=motivo)


def desenhar(app=None) -> str:
    return (app or criar_grafo_assistente()).get_graph().draw_ascii()
