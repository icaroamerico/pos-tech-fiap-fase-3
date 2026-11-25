# O QUE: carrega o índice FAISS e cria o retriever MMR.
# POR QUE: trazer trechos relevantes SEM repetir o mesmo conteúdo (diversidade de fontes).
# ABORDAGEM: LangGraph Aula 03 ("Relevância vs. Diversidade (MMR)"): search_type="mmr",
#            k=6, fetch_k=20, lambda_mult=0.7 (valores da aula). Busca expandida usa k/fetch_k maiores.
# IMPACTO: nos_rag.retrieve_documents usa criar_retriever; trocar parâmetros aqui afeta precision@k (Fase 10).

from functools import lru_cache
from pathlib import Path

from langchain_community.vectorstores import FAISS

import config
from src.rag.indexar import obter_embeddings

PARAMS_PADRAO = {"k": 6, "fetch_k": 20, "lambda_mult": 0.7}
PARAMS_EXPANDIDO = {"k": 10, "fetch_k": 40, "lambda_mult": 0.7}


def carregar_vectorstore(caminho: str | None = None) -> FAISS:
    """Lê config.VECTORSTORE_PATH na hora da chamada (permite trocar o índice nos testes)."""
    return _carregar(str(caminho or config.VECTORSTORE_PATH))


@lru_cache(maxsize=4)
def _carregar(caminho: str) -> FAISS:
    if not Path(caminho).exists():
        raise FileNotFoundError(f"Índice não encontrado em {caminho}; rode: python -m src.rag.indexar")
    # allow_dangerous_deserialization: o índice é gerado por nós mesmos (pickle local confiável).
    return FAISS.load_local(caminho, obter_embeddings(), allow_dangerous_deserialization=True)


def criar_retriever(vs: FAISS, expandido: bool = False):
    return vs.as_retriever(search_type="mmr", search_kwargs=PARAMS_EXPANDIDO if expandido else PARAMS_PADRAO)


# O MedQuAD fica num índice separado e entra com poucos trechos depois dos documentos internos: assim ele
# complementa a resposta sem tirar os protocolos do hospital do top-k (são ~400 pares contra 18 protocolos).
K_MEDQUAD = 2


def carregar_medquad(caminho: str | None = None) -> FAISS | None:
    from src.rag.indexar import caminho_indice_medquad
    destino = Path(caminho) if caminho else caminho_indice_medquad(config.VECTORSTORE_PATH)
    return _carregar(str(destino)) if destino.exists() else None


def recuperar(pergunta: str, expandido: bool = False) -> list:
    """Trechos internos (MMR) seguidos dos trechos mais próximos do MedQuAD, quando esse índice existe."""
    docs = criar_retriever(carregar_vectorstore(), expandido=expandido).invoke(pergunta)
    vs_medquad = carregar_medquad()
    if vs_medquad is not None:
        docs += vs_medquad.similarity_search(pergunta, k=K_MEDQUAD * (2 if expandido else 1))
    return docs
