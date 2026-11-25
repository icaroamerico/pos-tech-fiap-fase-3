# O QUE: testa o RAG (Fase 6) com 4 documentos de exemplo escritos à mão (tests/fixtures/documentos).
# POR QUE: aceite da Fase 6: pergunta de protocolo existente traz o doc_id certo; pergunta fora
#          da base cai no fallback. Embeddings REAIS (e5 local, grátis); filtro com LLM fake.
# OBS: a primeira execução baixa o modelo multilingual-e5-small (~470 MB) do Hugging Face.

from pathlib import Path

import pytest

import config
from src.rag import indexar, nos_rag, retriever

FIXTURES = Path(__file__).parent / "fixtures" / "documentos"


@pytest.fixture(scope="module")
def indice(tmp_path_factory):
    destino = tmp_path_factory.mktemp("vectorstore")
    indexar.criar_indice(FIXTURES, destino)
    original = config.VECTORSTORE_PATH
    config.VECTORSTORE_PATH = destino
    yield destino
    config.VECTORSTORE_PATH = original


def test_cabecalho_vira_metadata():
    docs = indexar.carregar_documentos(FIXTURES)
    assert {d.metadata["doc_id"] for d in docs} == {"PROT-INFE-003", "PROT-CARD-001", "PROT-INFE-001", "POP-001"}
    assert all(not d.page_content.startswith("doc_id") for d in docs)


def test_chunks_preservam_doc_id():
    chunks = indexar.dividir(indexar.carregar_documentos(FIXTURES))
    assert all(len(c.page_content) <= 1000 and c.metadata.get("doc_id") for c in chunks)


def test_busca_semantica_traz_protocolo_certo(indice):
    vs = retriever.carregar_vectorstore(str(indice))
    primeiro = vs.similarity_search("febre e secreção nasal purulenta há 12 dias, quando usar antibiótico?", k=1)[0]
    assert primeiro.metadata["doc_id"] == "PROT-INFE-003"
    primeiro = vs.similarity_search("paciente com dor no peito irradiando para o braço esquerdo", k=1)[0]
    assert primeiro.metadata["doc_id"] == "PROT-CARD-001"


def test_grafo_rag_pergunta_de_protocolo(indice):
    r = nos_rag.criar_grafo_rag().invoke(
        {"trace_id": "rag1", "pergunta": "Quando indicar antibiótico na rinossinusite com secreção purulenta?"})
    assert r["sem_base"] is False
    assert r["sources"][0] == "PROT-INFE-003"
    assert "(doc_id: PROT-INFE-003)" in r["contexto_rag"]


def test_grafo_rag_fora_da_base_cai_no_fallback(indice):
    r = nos_rag.criar_grafo_rag().invoke({"trace_id": "rag2", "pergunta": "Qual o horário do refeitório dos funcionários?"})
    assert r["sem_base"] is True and r["sources"] == []
    assert r["contexto_rag"] == nos_rag.SEM_INFORMACAO


def test_roteador_de_confianca():
    assert nos_rag.confidence_router({"confidence_score": 0.9}) == "generate_context"
    assert nos_rag.confidence_router({"confidence_score": 0.6}) == "expand_search"
    assert nos_rag.confidence_router({"confidence_score": 0.6, "busca_expandida": True}) == "generate_context"
    assert nos_rag.confidence_router({"confidence_score": 0.3, "busca_expandida": True}) == "fallback"
    assert nos_rag.confidence_router({"confidence_score": 0.0, "filtered_documents": []}) == "fallback"
