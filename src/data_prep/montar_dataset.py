# O QUE: converte os exemplos curados para o formato de mensagens (system, user, assistant), aplica o
#        formato de contexto do prompt de geração em ~30% dos exemplos e faz o split 80/10/10 por tipo.
# POR QUE: R1 (dataset de instrução). O system do treino é o MESMO texto da inferência (gerar_resposta),
#          e o formato do turno do usuário é o mesmo do PROMPT_GERACAO; senão o modelo aprende um
#          formato que não recebe em produção.
# ABORDAGEM: o texto do system e do turno com contexto vem de src/chains/prompts.py (nunca copiado).
#            Split feito dentro de cada tipo para manter a proporção de documentos em cada conjunto
#            [fora das aulas: split estratificado é prática de avaliação de ML, não de LangChain].
# IMPACTO: data/processed/{train,val,test}.jsonl são lidos pelo notebook de fine-tuning (Fase 3);
#          data/amostras/ recebe a amostra versionada no git.

import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import config
from src.chains.prompts import PROMPT_GERACAO, SEM_PACIENTE, SYSTEM_PROMPT_ASSISTENTE

PROCESSED = config.RAIZ / "data" / "processed"
AMOSTRAS = config.RAIZ / "data" / "amostras"
PROPORCAO_CONTEXTO = 0.30
SEED = 42
TAMANHO_AMOSTRA = 100
TIPOS_SEM_SORTEIO = {"contextual"}  # contextual sempre leva os blocos: é a única fonte do formato com dados do paciente


def turno_usuario(pergunta: str, contexto_paciente: str | None, trecho: str | None, doc_id: str | None) -> str:
    """Turno do usuário no formato exato do PROMPT_GERACAO (mesmo template usado na inferência)."""
    rag = f"[Trecho 1] (doc_id: {doc_id})\n{trecho}" if trecho and doc_id else "Nenhum trecho de protocolo foi consultado para esta pergunta."
    mensagens = PROMPT_GERACAO.format_messages(contexto_paciente=contexto_paciente or SEM_PACIENTE,
                                               contexto_rag=rag, pergunta=pergunta)
    return mensagens[1].content


def montar_exemplo(reg: dict, rng: random.Random) -> dict:
    assert reg["resposta"].rstrip().splitlines()[-1].startswith("Fonte:"), f"resposta sem Fonte: {reg['id']}"
    com_contexto = (reg["tipo"] in TIPOS_SEM_SORTEIO) or (rng.random() < PROPORCAO_CONTEXTO and bool(reg.get("trecho")))
    if com_contexto:
        usuario = turno_usuario(reg["pergunta"], reg.get("contexto_paciente"), reg.get("trecho"), reg.get("doc_id"))
    else:
        usuario = reg["pergunta"]
    return {
        "id": reg["id"],
        "tipo": reg["tipo"],
        "doc_id": reg.get("doc_id"),
        "com_contexto": com_contexto,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT_ASSISTENTE},
            {"role": "user", "content": usuario},
            {"role": "assistant", "content": reg["resposta"]},
        ],
    }


def dividir(exemplos: list[dict], seed: int = SEED) -> dict[str, list[dict]]:
    """Split 80/10/10 dentro de cada tipo; os tamanhos saem por arredondamento e o resto vai para treino."""
    rng = random.Random(seed)
    por_tipo: dict[str, list[dict]] = defaultdict(list)
    for e in exemplos:
        por_tipo[e["tipo"]].append(e)
    splits: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    for tipo in sorted(por_tipo):
        grupo = sorted(por_tipo[tipo], key=lambda e: e["id"])
        rng.shuffle(grupo)
        n = len(grupo)
        n_val = max(1, round(n * 0.10)) if n >= 10 else 0
        n_test = max(1, round(n * 0.10)) if n >= 10 else 0
        splits["test"] += grupo[:n_test]
        splits["val"] += grupo[n_test:n_test + n_val]
        splits["train"] += grupo[n_test + n_val:]
    return splits


def gravar(splits: dict[str, list[dict]], pasta: Path = PROCESSED) -> dict:
    pasta.mkdir(parents=True, exist_ok=True)
    resumo = {}
    for nome, registros in splits.items():
        with (pasta / f"{nome}.jsonl").open("w", encoding="utf-8") as f:
            for r in registros:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        resumo[nome] = {"exemplos": len(registros), "por_tipo": dict(Counter(r["tipo"] for r in registros)),
                        "com_contexto": sum(1 for r in registros if r["com_contexto"])}
    return resumo


def montar(registros: list[dict], pasta: Path = PROCESSED, amostras: Path = AMOSTRAS, seed: int = SEED) -> dict:
    rng = random.Random(seed)
    exemplos = [montar_exemplo(r, rng) for r in registros]
    splits = dividir(exemplos, seed)
    resumo = gravar(splits, pasta)
    amostras.mkdir(parents=True, exist_ok=True)
    with (amostras / "amostra_treino.jsonl").open("w", encoding="utf-8") as f:
        for r in splits["train"][:TAMANHO_AMOSTRA]:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return resumo
