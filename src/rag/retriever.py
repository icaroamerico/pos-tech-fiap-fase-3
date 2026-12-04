# O QUE: carrega o índice FAISS e cria o retriever MMR.
# POR QUE: trazer trechos relevantes SEM repetir o mesmo conteúdo (diversidade de fontes).
# ABORDAGEM: MMR (equilíbrio entre relevância e diversidade): search_type="mmr", k=6, fetch_k=20,
#            lambda_mult=0.7. Busca expandida usa k/fetch_k maiores.
# IMPACTO: nos_rag.retrieve_documents usa criar_retriever; trocar parâmetros aqui muda o recall@k
#          medido em src/avaliacao/avaliar_rag.py.

import re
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


# Pergunta sobre POP, laudo, receita ou medicamento: a busca fica como estava (MMR).
# As demais são perguntas de sintoma ou de conduta, e a resposta costuma estar num protocolo. Nelas, o índice
# costuma trazer receitas e laudos com mais palavras em comum com a pergunta e empurra o protocolo para fora do
# top-k. Medido em data/avaliacao/perguntas_rag.jsonl (36): o protocolo esperado no top-6 subiu de 24 para 28.
# Ajuste feito olhando esse mesmo conjunto, sem holdout: o número é otimista.
PADRAO_NAO_PROTOCOLO = re.compile(r"procedimento|laudo|receita|medicament|exame|\bPOP\b", re.IGNORECASE)
_PORCAO_BUSCA = 30  # quantos trechos similares são olhados antes de escolher os protocolos


def _protocolos_primeiro(vs: FAISS, pergunta: str, k: int) -> list:
    candidatos = vs.similarity_search(pergunta, k=_PORCAO_BUSCA)
    protocolos = [d for d in candidatos if str(d.metadata.get("doc_id", "")).startswith("PROT-")]
    demais = [d for d in candidatos if not str(d.metadata.get("doc_id", "")).startswith("PROT-")]
    return (protocolos + demais)[:k]


def _buscar_internos(vs: FAISS, texto: str, por_protocolo: bool, expandido: bool) -> list:
    if por_protocolo:
        return _protocolos_primeiro(vs, texto, PARAMS_EXPANDIDO["k"] if expandido else PARAMS_PADRAO["k"])
    return criar_retriever(vs, expandido=expandido).invoke(texto)


def _intercalar(a: list, b: list, k: int) -> list:
    """Um trecho de cada lista por vez, sem repetir trecho; completa com o que sobrar e corta em k."""
    saida, vistos = [], set()
    pares = [d for par in zip(a, b) for d in par] + a[len(b):] + b[len(a):]
    for d in pares:
        chave = (d.metadata.get("doc_id"), d.page_content)
        if chave not in vistos:
            vistos.add(chave)
            saida.append(d)
    return saida[:k]


def recuperar(pergunta: str, expandido: bool = False, consulta: str | None = None) -> list:
    """Trechos internos seguidos dos trechos mais próximos do MedQuAD, quando esse índice existe.

    `consulta` é a pergunta reescrita em termos clínicos (nó retrieve_documents). Quando vem, as duas buscas são
    intercaladas: a reescrita acha o protocolo que a pergunta descreve com palavras do dia a dia, e a original
    continua achando o que ela nomeia (POP, laudo, receita). O tipo de busca segue a pergunta original, porque a
    reescrita pode perder palavras como "laudo" ou "receita".
    Medido no protocolo esperado entre os 6 primeiros trechos: conjunto de ajuste (36) de 28 para 36; conjunto
    separado, não usado no ajuste (data/avaliacao/perguntas_rag_holdout.jsonl, 18), de 11 para 16.
    """
    vs = carregar_vectorstore()
    por_protocolo = not PADRAO_NAO_PROTOCOLO.search(pergunta)
    docs = _buscar_internos(vs, pergunta, por_protocolo, expandido)
    if consulta and consulta.strip() and consulta.strip() != pergunta.strip():
        k = PARAMS_EXPANDIDO["k"] if expandido else PARAMS_PADRAO["k"]
        docs = _intercalar(_buscar_internos(vs, consulta, por_protocolo, expandido), docs, k)
    vs_medquad = carregar_medquad()
    if vs_medquad is not None:
        docs += vs_medquad.similarity_search(pergunta, k=K_MEDQUAD * (2 if expandido else 1))
    return docs
