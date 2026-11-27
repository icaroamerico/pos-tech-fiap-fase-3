# O QUE: estados (TypedDict) dos dois grafos: EstadoAssistente (Fluxo A, perguntas do médico) e
#        EstadoAtendimento (Fluxo B, atendimento automatizado), mais dois utilitários de estado.
# POR QUE: o estado é o contrato entre os nós; os nomes de chave são lidos pela auditoria
#          (trace_id, thread_id, usuario_id, papel, fluxo, sources, violacoes_guardrail, decisao_humana).
# ABORDAGEM: TypedDict total=False (cada nó devolve só o que mudou). violacoes_guardrail usa um
#            reducer: os nós devolvem apenas os próprios resultados (é isso que vai para o log) e o
#            estado acumula a lista do turno; devolver None zera a lista no início de cada pergunta.
#            O resto das chaves é "último valor vence".
# IMPACTO: grafo_assistente.py e grafo_atendimento.py compilam StateGraph(Estado...); os nós de
#          src/rag/nos_rag.py funcionam nos dois porque as chaves do RAG têm os mesmos nomes.

from typing import Annotated, TypedDict

from langchain_core.documents import Document


def acumular_violacoes(atual: list[dict] | None, novo: list[dict] | None) -> list[dict]:
    """Reducer de violacoes_guardrail: None zera; lista é concatenada ao que já existe."""
    if novo is None:
        return []
    return [*(atual or []), *novo]


def fontes_do_estado(state: dict) -> list[str]:
    """Fontes válidas do turno: referência do prontuário primeiro, depois os doc_id do RAG, sem repetição."""
    vistas: list[str] = []
    for f in [state.get("fonte_paciente"), *(state.get("sources") or [])]:
        if f and f not in vistas:
            vistas.append(f)
    return vistas


class EstadoAssistente(TypedDict, total=False):
    # Identificação do turno (auditoria)
    trace_id: str
    thread_id: str
    usuario_id: int
    papel: str
    fluxo: str
    # Entrada e roteamento
    pergunta: str                    # já anonimizada pelo guardrail_entrada
    intencao: str
    origem_classificacao: str        # "llm" ou "fallback (...)"
    paciente_id: int | None
    bloqueado: bool
    motivo_recusa: str | None
    # Prontuário
    contexto_paciente: str
    fonte_paciente: str | None
    alergias_paciente: list[str]
    # RAG (mesmas chaves de src/rag/nos_rag.EstadoRAG)
    consulta_busca: str | None       # pergunta reescrita em termos clínicos para a busca
    raw_documents: list[Document]
    filtered_documents: list[Document]
    confidence_score: float
    busca_expandida: bool
    contexto_rag: str
    sources: list[str]
    sem_base: bool
    # Geração, guardrails e revisão
    resposta_modelo: str             # texto cru do LLM
    resposta_rascunho: str           # texto depois do guardrail de saída
    resposta_final: str
    violacoes_guardrail: Annotated[list[dict], acumular_violacoes]
    requer_revisao: bool
    decisao_humana: dict | None
    verificada_por_humano: bool
    conduta_id: int | None
    # Controle
    historico_decisoes: list[str]
    etapa_atual: str
    erro: str | None
    # Memória da conversa (persiste entre turnos do mesmo thread_id)
    paciente_em_foco: int | None
    historico_conversa: list[dict]


class EstadoAtendimento(TypedDict, total=False):
    trace_id: str
    thread_id: str
    usuario_id: int
    papel: str
    fluxo: str
    paciente_id: int
    # Coleta
    dados_paciente: dict             # obter_resumo_paciente (sem PII)
    fonte_paciente: str
    alergias_paciente: list[str]
    exames_pendentes: list[dict]
    exames_alterados: list[dict]
    contexto_paciente: str
    # Alertas (gravados antes da conduta, independentes da revisão)
    alertas: list[dict]
    # Conduta
    pergunta: str
    contexto_rag: str
    sources: list[str]
    sugestao_conduta: str            # texto cru do LLM
    resposta_rascunho: str           # sugestão depois do guardrail de saída
    resposta_final: str
    violacoes_guardrail: Annotated[list[dict], acumular_violacoes]
    requer_revisao: bool
    intencao: str                    # sempre "conduta" (usado pelos guardrails)
    decisao_humana: dict | None
    verificada_por_humano: bool
    conduta_id: int | None
    # Controle (padrão ReAct: cada agente grava Thought/Action/Observation)
    historico_decisoes: list[str]
    etapa_atual: str
    erro: str | None
