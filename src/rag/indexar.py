# O QUE: indexa protocolos, POPs e modelos internos (dados IMUTÁVEIS) num índice vetorial FAISS.
# POR QUE: R5/explainability: a resposta precisa de trechos dos protocolos com doc_id para citar
#          a fonte; o RAG traz o conteúdo sem depender só da memória do modelo treinado.
# ABORDAGEM: LangGraph Aula 03 ("Implementando os nós especializados") e POSTECH Aula 3-1
#            ("Base de dados vetorizada"): TextLoader + RecursiveCharacterTextSplitter(1000, 200)
#            + FAISS. Embeddings: multilingual-e5-small local (decisão 10) no lugar de
#            OpenAIEmbeddings; o e5 exige os prefixos "query: " e "passage: ".
#            aula usa langchain.text_splitter -> equivalente atual langchain_text_splitters.
# IMPACTO: vectorstore/ é lido por retriever.py e pelos nós do RAG; doc_id vai em metadata.
#
# Uso: python -m src.rag.indexar [pasta_de_documentos]

import hashlib
import json
import sys
from pathlib import Path

from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

import config

PASTA_DOCUMENTOS = config.RAIZ / "data" / "synthetic" / "documentos"
MEDQUAD_PT = config.RAIZ / "data" / "processed" / "medquad_pt.jsonl"
CAMPOS_CABECALHO = {"doc_id", "titulo", "tipo", "especialidade", "versao", "data"}


class E5Embeddings(Embeddings):
    """Adiciona os prefixos do e5 ("passage: " no índice, "query: " na busca)."""

    def __init__(self, model_name: str = config.EMBEDDINGS_MODEL):
        from langchain_huggingface import HuggingFaceEmbeddings
        self._base = HuggingFaceEmbeddings(model_name=model_name, encode_kwargs={"normalize_embeddings": True})

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._base.embed_documents([f"passage: {t}" for t in texts])

    def embed_query(self, text: str) -> list[float]:
        return self._base.embed_query(f"query: {text}")


_EMBEDDINGS: E5Embeddings | None = None


def obter_embeddings() -> E5Embeddings:
    """Carrega o modelo uma vez por processo (~470 MB na primeira execução, depois do cache local)."""
    global _EMBEDDINGS
    if _EMBEDDINGS is None:
        _EMBEDDINGS = E5Embeddings()
    return _EMBEDDINGS


def _ler_cabecalho(doc: Document) -> Document:
    """Cabeçalho 'chave: valor' até a primeira linha em branco vira metadata (doc_id, titulo, tipo...)."""
    linhas = doc.page_content.splitlines()
    meta, corpo_inicio = {}, 0
    for i, linha in enumerate(linhas):
        if not linha.strip():
            corpo_inicio = i + 1
            break
        chave, _, valor = linha.partition(":")
        if chave.strip().lower() in CAMPOS_CABECALHO:
            meta[chave.strip().lower()] = valor.strip()
    if "doc_id" not in meta:
        raise ValueError(f"Documento sem doc_id no cabeçalho: {doc.metadata.get('source')}")
    titulo = meta.get("titulo", "")
    corpo = "\n".join(linhas[corpo_inicio:]).strip()
    return Document(page_content=f"{titulo}\n{corpo}", metadata={**doc.metadata, **meta})


def carregar_documentos(pasta: Path = PASTA_DOCUMENTOS) -> list[Document]:
    arquivos = sorted(Path(pasta).glob("*.md")) + sorted(Path(pasta).glob("*.txt"))
    if not arquivos:
        raise FileNotFoundError(f"Nenhum documento .md/.txt em {pasta}")
    return [_ler_cabecalho(d) for a in arquivos for d in TextLoader(str(a), encoding="utf-8").load()]


TAMANHO_TRECHO = 1000
SOBREPOSICAO = 200


def dividir(documentos: list[Document]) -> list[Document]:
    """Trechos de até 1000 caracteres, todos começando pelo título do documento.
    Sem o título, só o primeiro trecho de cada documento dizia de que assunto ele trata, e perguntas curtas
    ("protocolo para dor torácica") não achavam os trechos do meio do protocolo."""
    trechos = []
    for doc in documentos:
        titulo = doc.metadata.get("titulo", "")
        corpo = doc.page_content.removeprefix(f"{titulo}\n") if titulo else doc.page_content
        espaco = TAMANHO_TRECHO - (len(titulo) + 1 if titulo else 0)
        splitter = RecursiveCharacterTextSplitter(chunk_size=espaco, chunk_overlap=min(SOBREPOSICAO, espaco // 4),
                                                  length_function=len, separators=["\n\n", "\n", ". ", " ", ""])
        for parte in splitter.split_text(corpo):
            texto = f"{titulo}\n{parte}" if titulo else parte
            trechos.append(Document(page_content=texto, metadata=dict(doc.metadata)))
    return trechos


def sem_duplicatas(trechos: list[Document]) -> tuple[list[Document], int]:
    """Remove trechos com texto idêntico (mesmo conteúdo sob doc_ids diferentes ocupava o top-k inteiro)."""
    vistos, unicos = set(), []
    for t in trechos:
        chave = hashlib.md5(t.page_content.encode("utf-8")).hexdigest()
        if chave not in vistos:
            vistos.add(chave)
            unicos.append(t)
    return unicos, len(trechos) - len(unicos)


def criar_indice(pasta: Path = PASTA_DOCUMENTOS, destino: Path = config.VECTORSTORE_PATH) -> FAISS:
    chunks, removidos = sem_duplicatas(dividir(carregar_documentos(pasta)))
    if removidos:
        print(f"[indexar] {removidos} trechos duplicados descartados")
    vs = FAISS.from_documents(chunks, obter_embeddings())
    vs.save_local(str(destino))
    return vs


def caminho_indice_medquad(base: Path | None = None) -> Path:
    """O índice do MedQuAD fica ao lado do índice interno (vectorstore -> vectorstore_medquad)."""
    base = Path(base or config.VECTORSTORE_PATH)
    return base.with_name(base.name + "_medquad")


def carregar_medquad(origem: Path = MEDQUAD_PT) -> list[Document]:
    """Pares do MedQuAD traduzidos. O doc_id é a URL de origem, a mesma que o fine-tuning aprendeu a citar,
    para que o guardrail G7 aceite essa fonte quando o trecho for recuperado."""
    docs = []
    for linha in Path(origem).read_text(encoding="utf-8").splitlines():
        if not linha.strip():
            continue
        r = json.loads(linha)
        docs.append(Document(page_content=f"{r['pergunta']}\n{r['resposta']}",
                             metadata={"doc_id": r["fonte"], "titulo": r["pergunta"], "tipo": "medquad",
                                       "id_medquad": r["id"]}))
    return docs


def criar_indice_medquad(origem: Path = MEDQUAD_PT, destino: Path | None = None) -> FAISS | None:
    if not Path(origem).exists():
        return None
    chunks, _ = sem_duplicatas(dividir(carregar_medquad(origem)))
    vs = FAISS.from_documents(chunks, obter_embeddings())
    vs.save_local(str(destino or caminho_indice_medquad()))
    return vs


if __name__ == "__main__":
    pasta = Path(sys.argv[1]) if len(sys.argv) > 1 else PASTA_DOCUMENTOS
    vs = criar_indice(pasta)
    print(f"Índice criado em {config.VECTORSTORE_PATH} com {vs.index.ntotal} trechos")
    if len(sys.argv) == 1:
        vs_mq = criar_indice_medquad()
        if vs_mq is not None:
            print(f"Índice do MedQuAD criado em {caminho_indice_medquad()} com {vs_mq.index.ntotal} trechos")
