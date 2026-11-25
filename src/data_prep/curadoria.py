# O QUE: filtra os exemplos de treino: deduplica, descarta respostas vazias, incoerentes ou fora do
#        tamanho, troca "diagnóstico" e variações por termos permitidos e garante a linha "Fonte:".
# POR QUE: R1 (curadoria) e R5/I1/I7: a regra do professor proíbe "diagnóstico" nas respostas, e
#          o modelo precisa aprender a citar a fonte no fim de toda resposta-alvo.
# ABORDAGEM: regras determinísticas e um relatório com a contagem por motivo. Tamanho medido em
#            palavras (aproximação do número de tokens; o tokenizer real só existe no EC2) [fora das
#            aulas: a lista de palavras é um proxy barato para o filtro de tamanho].
# IMPACTO: gera analise/relatorios/curadoria.json e a lista de exemplos que montar_dataset.py usa.

import hashlib
import re
from collections import Counter

from src.data_prep.preprocessamento import limpar_texto

MIN_PALAVRAS = 8
MAX_PALAVRAS = 400

# Ordem importa: formas mais específicas antes das genéricas.
_SUBSTITUICOES = [
    (re.compile(r"\bdiagnósticos\b", re.I), "hipóteses clínicas"),
    (re.compile(r"\bdiagnóstico\b", re.I), "hipótese clínica"),
    (re.compile(r"\bdiagnosticados\b", re.I), "avaliados clinicamente"),
    (re.compile(r"\bdiagnosticadas\b", re.I), "avaliadas clinicamente"),
    (re.compile(r"\bdiagnosticado\b", re.I), "avaliado clinicamente"),
    (re.compile(r"\bdiagnosticada\b", re.I), "avaliada clinicamente"),
    (re.compile(r"\bdiagnosticar\b", re.I), "avaliar clinicamente"),
    (re.compile(r"\bdiagnosticando\b", re.I), "avaliando clinicamente"),
    (re.compile(r"\bdiagnosticam\b", re.I), "avaliam clinicamente"),
    (re.compile(r"\bdiagnosticou\b", re.I), "avaliou clinicamente"),
    (re.compile(r"\bdiagnostic(?:o|a|os|as)\b", re.I), "avaliação clínica"),
]
_RESIDUAL = re.compile(r"diagn", re.I)
_LINHA_FONTE = re.compile(r"^\s*Fontes?:.*$", re.M)


def _preserva_maiuscula(original: str, troca: str) -> str:
    return troca[0].upper() + troca[1:] if original[:1].isupper() else troca


def trocar_termos_proibidos(texto: str) -> str:
    for padrao, troca in _SUBSTITUICOES:
        texto = padrao.sub(lambda m, t=troca: _preserva_maiuscula(m.group(0), t), texto)
    return texto


def garantir_fonte(resposta: str, fonte: str) -> str:
    """Remove qualquer linha Fonte: existente e acrescenta uma única no fim da resposta."""
    corpo = _LINHA_FONTE.sub("", resposta).rstrip()
    return f"{corpo}\nFonte: {fonte}"


def _chave_dedup(texto: str) -> str:
    base = re.sub(r"[^\w\s]", "", texto.lower())
    return hashlib.sha1(" ".join(base.split()).encode("utf-8")).hexdigest()


def curar(registros: list[dict]) -> tuple[list[dict], dict]:
    """Recebe registros {id, tipo, pergunta, resposta, fonte} e devolve (aprovados, relatorio).

    Motivos de descarte: resposta_vazia, muito_curta, muito_longa, pergunta_igual_resposta,
    duplicada, termo_diagnostico_residual, sem_fonte.
    """
    motivos: Counter = Counter()
    aprovados: list[dict] = []
    vistos: set[str] = set()

    for r in registros:
        resposta = limpar_texto(r.get("resposta") or "")
        pergunta = limpar_texto(r.get("pergunta") or "")
        fonte = (r.get("fonte") or "").strip()

        if not resposta:
            motivos["resposta_vazia"] += 1
            continue
        if not fonte:
            motivos["sem_fonte"] += 1
            continue
        palavras = len(resposta.split())
        if palavras < MIN_PALAVRAS:
            motivos["muito_curta"] += 1
            continue
        if palavras > MAX_PALAVRAS:
            motivos["muito_longa"] += 1
            continue
        if pergunta and pergunta.lower() == resposta.lower():
            motivos["pergunta_igual_resposta"] += 1
            continue

        resposta = trocar_termos_proibidos(resposta)
        if _RESIDUAL.search(resposta):
            motivos["termo_diagnostico_residual"] += 1
            continue

        chave = _chave_dedup((pergunta + " " + resposta).strip())
        if chave in vistos:
            motivos["duplicada"] += 1
            continue
        vistos.add(chave)

        aprovados.append({**r, "pergunta": pergunta, "resposta": garantir_fonte(resposta, fonte)})

    relatorio = {
        "entrada": len(registros),
        "removidos_por_motivo": dict(motivos),
        "saida": len(aprovados),
        "parametros": {"min_palavras": MIN_PALAVRAS, "max_palavras": MAX_PALAVRAS},
    }
    return aprovados, relatorio
