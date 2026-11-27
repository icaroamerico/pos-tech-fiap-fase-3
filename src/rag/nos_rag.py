# O QUE: nós do RAG de protocolos: recuperar -> filtrar/rankear -> roteador de confiança ->
#        (busca expandida | montar contexto | fallback) + o subgrafo que os liga.
# POR QUE: R5 + explainability: o contexto entregue ao modelo leva o doc_id de cada trecho e a
#          lista de fontes que o guardrail G7 usa para validar a citação.
# ABORDAGEM: RAGNodes da LangGraph Aula 03 (retrieve_documents, filter_and_rank com nota de
#            relevância, generate_context) e confidence_router (>0,8 gera; >0,5 expande; senão
#            fallback). Diferença [fora das aulas: os trechos são avaliados numa ÚNICA chamada
#            com saída JSON, em vez de uma chamada por trecho, para reduzir latência e custo].
# IMPACTO: o Fluxo A (Fase 7) reusa estes nós; criar_grafo_rag() existe para testar o RAG isolado.

from typing import TypedDict

from langchain_core.documents import Document
from langchain_core.output_parsers import JsonOutputParser, StrOutputParser
from langgraph.graph import END, StateGraph

from src.chains.prompts import PROMPT_FILTRO_RELEVANCIA, PROMPT_REESCRITA_BUSCA
from src.llm.fabrica_llm import get_llm
from src.observabilidade.auditoria import monitor_node_execution
from src.rag.retriever import recuperar

LIMIAR_GERAR = 0.8
LIMIAR_EXPANDIR = 0.5
MAX_TRECHOS_CONTEXTO = 4
MARGEM_NOTA = 2  # trechos com nota até 2 pontos abaixo da melhor entram no contexto
SEM_INFORMACAO = "Não há informação suficiente nos protocolos internos."


class EstadoRAG(TypedDict, total=False):
    trace_id: str
    # Campos só de auditoria: quando o subgrafo roda dentro do Fluxo B, os eventos herdam a origem.
    thread_id: str
    usuario_id: int
    papel: str
    fluxo: str
    pergunta: str
    consulta_busca: str | None
    raw_documents: list[Document]
    filtered_documents: list[Document]
    confidence_score: float
    busca_expandida: bool
    contexto_rag: str
    sources: list[str]
    sem_base: bool
    historico_decisoes: list[str]


def _hist(state: dict, texto: str) -> list[str]:
    return [*state.get("historico_decisoes", []), texto]


def reescrever_consulta(pergunta: str) -> str | None:
    """Pergunta em termos clínicos para a busca. Se o LLM falhar, a busca segue só com a pergunta original."""
    try:
        texto = (PROMPT_REESCRITA_BUSCA | get_llm("reescrita") | StrOutputParser()).invoke({"pergunta": pergunta})
    except Exception:  # sem a reescrita a busca continua funcionando, só fica menos precisa
        return None
    linhas = [l.strip() for l in texto.strip().splitlines() if l.strip()]
    return linhas[0][:300] if linhas else None


@monitor_node_execution
def retrieve_documents(state: dict) -> dict:
    expandido = state.get("busca_expandida", False)
    # A reescrita é feita uma vez por pergunta; a busca expandida reaproveita a do estado.
    consulta = state.get("consulta_busca") if expandido else reescrever_consulta(state["pergunta"])
    docs = recuperar(state["pergunta"], expandido=expandido, consulta=consulta)
    return {"raw_documents": docs, "consulta_busca": consulta,
            "historico_decisoes": _hist(state, f"RAG: {len(docs)} trechos recuperados (expandido={expandido}; "
                                               f"consulta: {consulta or 'só a pergunta'})")}


@monitor_node_execution
def filter_and_rank(state: dict) -> dict:
    docs = state.get("raw_documents", [])
    if not docs:
        return {"filtered_documents": [], "confidence_score": 0.0}
    # O trecho vai inteiro (até ~1.000 caracteres). Cortado em 500, o filtro deixava de ver a parte que responde
    # à pergunta e descartava o protocolo certo mesmo quando ele vinha em 1º lugar na busca.
    trechos = "\n\n".join(f"[Trecho {i}] {d.page_content}" for i, d in enumerate(docs, 1))
    cadeia = PROMPT_FILTRO_RELEVANCIA | get_llm("filtro") | JsonOutputParser()
    try:
        avaliacoes = cadeia.invoke({"pergunta": state["pergunta"], "trechos": trechos})
    except Exception as exc:  # fallback da aula: mantém os 3 primeiros com confiança média
        return {"filtered_documents": docs[:3], "confidence_score": 0.5,
                "historico_decisoes": _hist(state, f"RAG: falha no filtro ({type(exc).__name__}); usando 3 primeiros")}
    pares = [(docs[a["trecho"] - 1], a.get("nota", 5)) for a in avaliacoes
             if a.get("relevante") and 1 <= a.get("trecho", 0) <= len(docs)]
    pares.sort(key=lambda p: p[1], reverse=True)
    # Confiança = melhor nota: um trecho bom basta para responder. Com a média, trechos fracos marcados como
    # relevantes puxavam a nota para baixo e mandavam para o fallback perguntas que tinham o protocolo certo.
    melhor = pares[0][1] if pares else 0
    confianca = melhor / 10
    # Só vão para o modelo os trechos perto da melhor nota. Trechos fracos de outros protocolos faziam o modelo
    # pequeno usar ou citar o protocolo errado.
    escolhidos = [d for d, n in pares if n >= melhor - MARGEM_NOTA][:MAX_TRECHOS_CONTEXTO]
    return {"filtered_documents": escolhidos, "confidence_score": round(confianca, 3),
            "historico_decisoes": _hist(state, f"RAG: {len(pares)} relevantes, {len(escolhidos)} no contexto, "
                                               f"confiança {confianca:.2f}")}


def confidence_router(state: dict) -> str:
    c = state.get("confidence_score", 0.0)
    if c > LIMIAR_GERAR or (c > LIMIAR_EXPANDIR and state.get("busca_expandida")):
        return "generate_context"
    if c > LIMIAR_EXPANDIR:
        return "expand_search"
    if not state.get("busca_expandida") and state.get("filtered_documents"):
        return "expand_search"
    return "fallback"


@monitor_node_execution
def expand_search(state: dict) -> dict:
    return {"busca_expandida": True, "historico_decisoes": _hist(state, "RAG: confiança média, expandindo a busca")}


@monitor_node_execution
def generate_context(state: dict) -> dict:
    partes, fontes = [], []
    for i, d in enumerate(state.get("filtered_documents", []), 1):
        doc_id = d.metadata.get("doc_id", "desconhecido")
        partes.append(f"[Trecho {i}] (doc_id: {doc_id})\n{d.page_content}")
        if doc_id not in fontes:
            fontes.append(doc_id)
    return {"contexto_rag": "\n\n".join(partes), "sources": fontes, "sem_base": False}


@monitor_node_execution
def fallback(state: dict) -> dict:
    return {"contexto_rag": SEM_INFORMACAO, "sources": [], "sem_base": True,
            "historico_decisoes": _hist(state, "RAG: sem trechos relevantes, fallback")}


def criar_grafo_rag():
    """Subgrafo do RAG (mesma estrutura do create_rag_graph da LangGraph Aula 03, sem a geração final)."""
    g = StateGraph(EstadoRAG)
    for no in (retrieve_documents, filter_and_rank, expand_search, generate_context, fallback):
        g.add_node(no.__name__, no)
    g.set_entry_point("retrieve_documents")
    g.add_edge("retrieve_documents", "filter_and_rank")
    g.add_conditional_edges("filter_and_rank", confidence_router,
                            {"generate_context": "generate_context", "expand_search": "expand_search",
                             "fallback": "fallback"})
    g.add_edge("expand_search", "retrieve_documents")
    g.add_edge("generate_context", END)
    g.add_edge("fallback", END)
    return g.compile()
