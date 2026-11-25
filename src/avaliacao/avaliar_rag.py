# O QUE: mede a qualidade da recuperação do RAG: para cada protocolo do catálogo, faz perguntas sobre o
#        tema e verifica se o doc_id correto aparece entre os k primeiros trechos recuperados.
# POR QUE: R5 (contextualizar a resposta com a base interna) e explainability: se o protocolo certo não
#          é recuperado, a resposta cai no fallback ou usa fonte errada. É a métrica de recall da Fase 6.
# ABORDAGEM: dois conjuntos de perguntas, sem LLM pago. (1) "titulo": modelo fixo a partir do título do
#            catálogo, com alta sobreposição de palavras com o documento (limite superior). (2) "sintoma":
#            data/avaliacao/perguntas_rag.jsonl, cenários clínicos escritos sem o título do protocolo
#            (ex.: "aperto no peito" para o protocolo de dor torácica), mais próximos de uma pergunta real.
#            Métricas recall@k e MRR com o retriever de produção (MMR k=6 e k=10)
#            [fora das aulas: recall@k e MRR são métricas padrão de recuperação de informação]
# IMPACTO: grava analise/relatorios/rag.json; a Fase 10 usa esse arquivo no relatório final.

import json
from collections import defaultdict
from statistics import mean

import config
from src.dominio.catalogo import PROTOCOLOS
from src.rag.retriever import carregar_vectorstore

SAIDA = config.RAIZ / "analise" / "relatorios" / "rag.json"
PERGUNTAS_SINTOMA = config.RAIZ / "data" / "avaliacao" / "perguntas_rag.jsonl"
MODELOS_PERGUNTA = [
    "Qual o protocolo para {tema}?",
    "Qual a conduta para {tema}?",
]


def _tema(titulo: str) -> str:
    return titulo[0].lower() + titulo[1:]


def casos() -> list[dict]:
    """Uma pergunta por modelo e protocolo: o doc_id esperado é o do próprio protocolo."""
    saida = []
    for p in PROTOCOLOS:
        for modelo in MODELOS_PERGUNTA:
            saida.append({"doc_id": p["doc_id"], "pergunta": modelo.format(tema=_tema(p["titulo"]))})
    return saida


def casos_sintoma() -> list[dict]:
    return [json.loads(l) for l in PERGUNTAS_SINTOMA.read_text(encoding="utf-8").splitlines() if l.strip()]


def _posicao(recuperados: list[str], esperado: str) -> int | None:
    """Posição (1-based) do primeiro trecho do doc esperado; None se não apareceu."""
    for i, doc_id in enumerate(recuperados, 1):
        if doc_id == esperado:
            return i
    return None


def avaliar(recuperar, k: int, lista: list[dict] | None = None) -> dict:
    """recuperar(pergunta) -> lista de doc_id na ordem recuperada. Devolve recall@k e MRR."""
    pos = []
    for c in lista if lista is not None else casos():
        ids = recuperar(c["pergunta"])[:k]
        pos.append(_posicao(ids, c["doc_id"]))
    hits = [p for p in pos if p is not None and p <= k]
    rr = [1 / p if p else 0.0 for p in pos]
    return {"k": k, "casos": len(pos), "recall_at_k": round(len(hits) / len(pos), 3), "mrr": round(mean(rr), 3)}


def recuperador_producao(expandido: bool = False):
    from src.rag.retriever import criar_retriever
    vs = carregar_vectorstore()
    retriever = criar_retriever(vs, expandido=expandido)

    def _r(pergunta: str) -> list[str]:
        return [d.metadata.get("doc_id") for d in retriever.invoke(pergunta)]
    return _r


def por_protocolo(recuperar, k: int, lista: list[dict] | None = None) -> dict:
    resultado = defaultdict(list)
    for c in lista if lista is not None else casos():
        ids = recuperar(c["pergunta"])[:k]
        resultado[c["doc_id"]].append(_posicao(ids, c["doc_id"]) is not None)
    return {d: sum(v) / len(v) for d, v in resultado.items()}


def falhas(recuperar, k: int, lista: list[dict]) -> list[dict]:
    """Perguntas em que o protocolo esperado não veio entre os k primeiros, com o que veio no lugar."""
    saida = []
    for c in lista:
        ids = recuperar(c["pergunta"])[:k]
        if _posicao(ids, c["doc_id"]) is None:
            saida.append({"pergunta": c["pergunta"], "esperado": c["doc_id"], "recuperados": ids})
    return saida


def main() -> dict:
    recuperar = recuperador_producao()
    recuperar_expandido = recuperador_producao(expandido=True)
    sintoma = casos_sintoma()
    relatorio = {
        "titulo_mmr_k6": avaliar(recuperar, 6),
        "titulo_mmr_k10": avaliar(recuperar_expandido, 10),
        "sintoma_mmr_k6": avaliar(recuperar, 6, sintoma),
        "sintoma_mmr_k10": avaliar(recuperar_expandido, 10, sintoma),
        "falhas_titulo_k6": sorted(d for d, r in por_protocolo(recuperar, 6).items() if r < 1),
        "falhas_sintoma_k6": falhas(recuperar, 6, sintoma),
        "limitacoes": ("perguntas de 'titulo' repetem o título do protocolo (limite superior). Perguntas de "
                       "'sintoma' foram escritas pelo autor do projeto, sem revisão de médico; servem para "
                       "comparar versões do índice, não como recall de produção."),
    }
    SAIDA.parent.mkdir(parents=True, exist_ok=True)
    SAIDA.write_text(json.dumps(relatorio, ensure_ascii=False, indent=2), encoding="utf-8")
    return relatorio


if __name__ == "__main__":
    print(json.dumps(main(), ensure_ascii=False, indent=2))
