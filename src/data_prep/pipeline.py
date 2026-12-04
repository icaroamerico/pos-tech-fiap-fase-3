# O QUE: executa as etapas sem custo da preparação de dados na ordem certa: anonimiza os documentos gerados e
#        gera analise/relatorios/anonimizacao.json (PII antes e depois); cura os pares de perguntas e
#        respostas e monta o dataset; grava analise/relatorios/curadoria.json.
# POR QUE: R1 (anonimização e curadoria visíveis e medidas). O relatório "antes e depois" é a evidência
#          da anonimização: o "depois" precisa ser zero.
# ABORDAGEM: anonimizar() e contar_pii() do módulo único de regex (o mesmo que o guardrail G4 usa).
#            Os nomes gerados vêm dos .json de data/raw/documentos/, porque regex não acha nomes sem lista.
# IMPACTO: data/synthetic/documentos/ (documentos anonimizados, usados pelo RAG) e data/processed/*.jsonl.
#
# Uso:
#   python -m src.data_prep.pipeline anonimizar
#   python -m src.data_prep.pipeline montar

import json
import sys
from collections import Counter
from pathlib import Path

import config
from src.data_prep.anonimizacao import anonimizar, contar_pii
from src.data_prep.curadoria import curar
from src.data_prep.gerar_sinteticos import MEDQUAD_PT, QA_BRUTAS, RAW_DOCS, SYN_DOCS
from src.data_prep.montar_dataset import montar

RELATORIOS = config.RAIZ / "analise" / "relatorios"


def _ler_jsonl(caminho: Path) -> list[dict]:
    if not caminho.exists():
        return []
    return [json.loads(l) for l in caminho.read_text(encoding="utf-8").splitlines() if l.strip()]


def anonimizar_documentos(raw: Path = RAW_DOCS, destino: Path = SYN_DOCS) -> dict:
    destino.mkdir(parents=True, exist_ok=True)
    antes: Counter = Counter()
    depois: Counter = Counter()
    esperado: Counter = Counter()
    docs = 0
    for md in sorted(raw.glob("*.md")):
        meta = json.loads(md.with_suffix(".json").read_text(encoding="utf-8"))
        nomes = meta["nomes"]
        texto = md.read_text(encoding="utf-8")
        antes += contar_pii(texto, nomes)
        anonimo = anonimizar(texto, nomes)
        depois += contar_pii(anonimo, nomes)
        esperado += Counter(meta["pii_inseridas"])
        (destino / md.name).write_text(anonimo, encoding="utf-8")
        docs += 1
    relatorio = {
        "documentos": docs,
        "pii_inseridas_pelo_gerador": dict(esperado),
        "antes": dict(antes),
        "depois": dict(depois),
        "total_antes": sum(antes.values()),
        "total_depois": sum(depois.values()),
    }
    RELATORIOS.mkdir(parents=True, exist_ok=True)
    (RELATORIOS / "anonimizacao.json").write_text(json.dumps(relatorio, ensure_ascii=False, indent=2), encoding="utf-8")
    return relatorio


def _anonimizar_texto_qa(registros: list[dict]) -> Counter:
    """Defesa extra: PII que tenha escapado ao gerador é removida dos pares antes da curadoria."""
    contagem: Counter = Counter()
    for r in registros:
        for campo in ("pergunta", "resposta"):
            contagem += contar_pii(r[campo])
            r[campo] = anonimizar(r[campo])
    return contagem


def curar_e_montar() -> dict:
    registros = _ler_jsonl(QA_BRUTAS) + _ler_jsonl(MEDQUAD_PT)
    pii_qa = _anonimizar_texto_qa(registros)
    aprovados, relatorio_cura = curar(registros)
    relatorio_cura["pii_removida_nos_pares"] = dict(pii_qa)
    RELATORIOS.mkdir(parents=True, exist_ok=True)
    (RELATORIOS / "curadoria.json").write_text(json.dumps(relatorio_cura, ensure_ascii=False, indent=2), encoding="utf-8")
    resumo = montar(aprovados)
    return {"curadoria": relatorio_cura, "splits": resumo}


def main(argv=None) -> int:
    etapa = (argv or sys.argv[1:] or [""])[0]
    if etapa == "anonimizar":
        print(json.dumps(anonimizar_documentos(), ensure_ascii=False, indent=2))
    elif etapa == "montar":
        print(json.dumps(curar_e_montar(), ensure_ascii=False, indent=2))
    else:
        print("uso: python -m src.data_prep.pipeline {anonimizar|montar}")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
