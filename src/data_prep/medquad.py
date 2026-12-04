# O QUE: lê o repositório MedQuAD (clonado em data/raw/MedQuAD), extrai pares pergunta/resposta com a
#        URL de origem e seleciona uma amostra reprodutível das fontes clínicas coerentes com os protocolos.
# POR QUE: R1 (dataset público sugerido no enunciado) e registro do ponto de partida. A URL de cada
#          par vira a fonte citada no treino, o que sustenta a explainability.
# ABORDAGEM: parse de XML com ElementTree (biblioteca padrão); seleção com random.Random(seed) para
#            reprodutibilidade. A tradução para PT-BR NÃO é feita aqui (custo); fica em gerar_sinteticos.py.
# IMPACTO: gera data/processed/medquad_en.jsonl (entrada da tradução) e alimenta curadoria.py depois da tradução.

import json
import random
import xml.etree.ElementTree as ET
from pathlib import Path

import config

RAIZ_MEDQUAD = config.RAIZ / "data" / "raw" / "MedQuAD"
# Fontes com foco clínico próximo aos protocolos do catálogo (neurologia, cardiopulmonar, endócrino/renal, infecção).
PASTAS_COERENTES = ["5_NIDDK_QA", "6_NINDS_QA", "8_NHLBI_QA_XML", "9_CDC_QA"]
SAIDA = config.RAIZ / "data" / "processed" / "medquad_en.jsonl"
SEED = 42
N_AMOSTRA = 400


def parse_documento(caminho: Path, pasta: str = "") -> list[dict]:
    """Pares do XML. O id leva o número da pasta: o mesmo id de documento se repete entre pastas do MedQuAD
    (22 colisões na amostra de 400), e ids repetidos misturavam pares na tradução e na curadoria."""
    raiz = ET.parse(caminho).getroot()
    url = raiz.get("url", "").strip()
    doc_id = raiz.get("id", caminho.stem)
    prefixo = f"{pasta.split('_', 1)[0]}-" if pasta else ""
    pares = []
    for qa in raiz.iter("QAPair"):
        pergunta = qa.findtext("Question") or ""
        resposta = qa.findtext("Answer") or ""
        if pergunta.strip() and resposta.strip():
            pares.append({"id": f"medquad-{prefixo}{doc_id}-{qa.get('pid', '0')}", "tipo": "medquad",
                          "pergunta": pergunta.strip(), "resposta": resposta.strip(), "fonte": url})
    return pares


def coletar(pastas: list[str] = PASTAS_COERENTES, raiz: Path = RAIZ_MEDQUAD) -> list[dict]:
    registros = []
    for pasta in pastas:
        for xml in sorted((raiz / pasta).glob("*.xml")):
            registros.extend(parse_documento(xml, pasta))
    return registros


def selecionar(registros: list[dict], n: int = N_AMOSTRA, seed: int = SEED) -> list[dict]:
    if len(registros) <= n:
        return registros
    return random.Random(seed).sample(registros, n)


def main() -> None:
    registros = coletar()
    amostra = selecionar(registros)
    SAIDA.parent.mkdir(parents=True, exist_ok=True)
    with SAIDA.open("w", encoding="utf-8") as f:
        for r in amostra:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"MedQuAD: {len(registros)} pares nas pastas {PASTAS_COERENTES}; amostra de {len(amostra)} em {SAIDA}")


if __name__ == "__main__":
    main()
