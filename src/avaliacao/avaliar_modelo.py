# O QUE: A/B entre o modelo base e o fine-tuned no split de teste: gera as respostas pelo Ollama do EC2
#        e calcula BLEU, F1 de tokens, taxa de Fonte: válida e taxa de palavra proibida.
# POR QUE: Fase 10. O requisito é mostrar se o fine-tuning mudou o comportamento de forma mensurável,
#          com números reais e não estimados.
# ABORDAGEM: respostas geradas com o mesmo system e a mesma pergunta do teste; métricas de sobreposição
#            (sacrebleu corpus BLEU; F1 de tokens no estilo SQuAD) [fora das aulas: F1 de tokens é a
#            métrica padrão de QA extrativo]. Perplexidade vem do notebook (Fase 3), não é recalculada aqui.
#            Cada resposta é gravada com o motivo de parada do Ollama (done_reason), para separar resposta
#            cortada pelo limite de tokens de resposta sem fonte; o intervalo de 95% vem de bootstrap.
#            A quantização de cada modelo é lida do Ollama, para o JSON dizer se a comparação é justa.
# IMPACTO: grava analise/relatorios/metricas_modelo.json e analise/relatorios/<execucao>/respostas_ab.jsonl.
#
# Uso: python -m src.avaliacao.avaliar_modelo [--execucao v2]

import argparse
import json
import random
import re
import urllib.request
from collections import Counter

import sacrebleu

import config

TESTE = config.RAIZ / "data" / "processed" / "test.jsonl"
RELATORIOS = config.RAIZ / "analise" / "relatorios"
PALAVRA_PROIBIDA = re.compile(r"diagn", re.I)
FONTE = re.compile(r"^Fonte:\s*(.+)$", re.M)
MODELOS = {"base": config.LLM_BASE_MODEL, "finetuned": config.LLM_FINETUNED_MODEL}
TIMEOUT_S = 300
# Mesmas opções do app para os dois modelos (config.OLLAMA_OPCOES, com penalidade de repetição). A primeira
# comparação da v2 rodou só com temperature 0.2 e num_predict 1024; o resultado dela ficou em
# analise/relatorios/v2/metricas_modelo_sem_penalidade.json.
OPCOES = dict(config.OLLAMA_OPCOES)
NUM_PREDICT = OPCOES["num_predict"]
REAMOSTRAGENS = 1000


def _tokens(texto: str) -> list[str]:
    return re.findall(r"\w+", texto.lower())


def f1_tokens(predito: str, referencia: str) -> float:
    p, r = Counter(_tokens(predito)), Counter(_tokens(referencia))
    comum = sum((p & r).values())
    if comum == 0:
        return 0.0
    precisao, revocacao = comum / sum(p.values()), comum / sum(r.values())
    return 2 * precisao * revocacao / (precisao + revocacao)


def _post(caminho: str, corpo: dict) -> dict:
    req = urllib.request.Request(f"{config.OLLAMA_BASE_URL}{caminho}", data=json.dumps(corpo).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=TIMEOUT_S) as r:
        return json.loads(r.read())


def gerar(modelo: str, mensagens: list[dict]) -> dict:
    r = _post("/api/chat", {"model": modelo, "messages": mensagens, "stream": False, "options": OPCOES})
    return {"texto": r["message"]["content"].strip(), "done_reason": r.get("done_reason"),
            "tokens_saida": r.get("eval_count")}


def quantizacao(modelo: str) -> str | None:
    try:
        return _post("/api/show", {"model": modelo}).get("details", {}).get("quantization_level")
    except Exception:  # informação auxiliar: sem ela, o JSON registra None
        return None


def avaliar_resposta(predita: str, referencia: str, fontes_validas: set[str]) -> dict:
    fontes = FONTE.findall(predita)
    ultima = fontes[-1].strip() if fontes else ""
    return {
        "tem_fonte": bool(fontes),
        "fonte_valida": any(f in ultima for f in fontes_validas) if fontes_validas else False,
        "proibida": bool(PALAVRA_PROIBIDA.search(predita)),
        "f1": f1_tokens(predita, referencia),
    }


def _metricas(ok: list[dict]) -> dict:
    bleu = sacrebleu.corpus_bleu([r["predita"] for r in ok], [[r["referencia"] for r in ok]]).score
    return {
        "bleu": bleu,
        "f1_tokens": sum(r["f1"] for r in ok) / len(ok),
        "taxa_fonte": sum(r["tem_fonte"] for r in ok) / len(ok),
        "taxa_fonte_valida": sum(r["fonte_valida"] for r in ok) / len(ok),
        "taxa_palavra_proibida": sum(r["proibida"] for r in ok) / len(ok),
    }


def _bootstrap(ok: list[dict], semente: int = 42) -> dict:
    """Intervalo de 95% de cada métrica, reamostrando os exemplos do teste com reposição."""
    rng = random.Random(semente)
    amostras = [_metricas([rng.choice(ok) for _ in ok]) for _ in range(REAMOSTRAGENS)]
    ic = {}
    for nome in amostras[0]:
        valores = sorted(a[nome] for a in amostras)
        ic[nome] = [round(valores[int(0.025 * REAMOSTRAGENS)], 4), round(valores[int(0.975 * REAMOSTRAGENS) - 1], 4)]
    return ic


def resumir(registros: list[dict]) -> dict:
    ok = [r for r in registros if "erro" not in r]
    if not ok:
        return {"n": 0, "erros": len(registros)}
    m = _metricas(ok)
    return {
        "n": len(ok),
        "erros": len(registros) - len(ok),
        "bleu": round(m["bleu"], 2),
        "f1_tokens": round(m["f1_tokens"], 4),
        "taxa_fonte": round(m["taxa_fonte"], 4),
        "taxa_fonte_valida": round(m["taxa_fonte_valida"], 4),
        "taxa_palavra_proibida": round(m["taxa_palavra_proibida"], 4),
        "taxa_cortada_no_limite": round(sum(r.get("done_reason") == "length" for r in ok) / len(ok), 4),
        "ic95": _bootstrap(ok),
    }


def _ler_perplexidade(execucao: str) -> dict | None:
    caminho = RELATORIOS / execucao / "perplexidade.json"
    return json.loads(caminho.read_text(encoding="utf-8")) if caminho.exists() else None


def main(execucao: str = "v2") -> dict:
    exemplos = [json.loads(l) for l in TESTE.read_text(encoding="utf-8").splitlines() if l.strip()]
    resultado, todas = {}, []
    for nome, modelo in MODELOS.items():
        registros = []
        for ex in exemplos:
            msgs = ex["messages"]
            referencia = msgs[-1]["content"]
            fontes_validas = {ex.get("doc_id")} if ex.get("doc_id") else set()
            try:
                g = gerar(modelo, msgs[:-1])
            except Exception as e:  # registra e segue; o número de erros vai para o JSON
                registros.append({"id": ex["id"], "erro": f"{type(e).__name__}: {str(e)[:200]}"})
                continue
            registros.append({"id": ex["id"], "tipo": ex.get("tipo"), "com_contexto": ex.get("com_contexto"),
                              "predita": g["texto"], "referencia": referencia, "done_reason": g["done_reason"],
                              "tokens_saida": g["tokens_saida"], **avaliar_resposta(g["texto"], referencia, fontes_validas)})
        resultado[nome] = {"modelo": modelo, "quantizacao": quantizacao(modelo), **resumir(registros)}
        todas += [{"modelo": nome, **r} for r in registros]
    q_base, q_ft = resultado["base"]["quantizacao"], resultado["finetuned"]["quantizacao"]
    observacao = (f"base em {q_base} e fine-tuned em {q_ft}: mesma quantização, a diferença vem do fine-tuning."
                  if q_base and q_base == q_ft else
                  f"base em {q_base} e fine-tuned em {q_ft}: a comparação mistura quantização e fine-tuning.")
    saida = {
        "execucao": execucao, "n_exemplos_teste": len(exemplos), "num_predict": NUM_PREDICT, "opcoes": OPCOES,
        "base": resultado["base"], "finetuned": resultado["finetuned"], "observacao": observacao,
        "fonte_valida_definicao": ("a última linha Fonte: contém o doc_id (ou a URL) do próprio exemplo de teste; "
                                   "sem contexto recuperado, o modelo só acerta se lembrar o identificador do treino"),
        "perplexidade": _ler_perplexidade(execucao),
    }
    destino = RELATORIOS / execucao
    destino.mkdir(parents=True, exist_ok=True)
    with (destino / "respostas_ab.jsonl").open("w", encoding="utf-8") as f:
        for r in todas:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (RELATORIOS / "metricas_modelo.json").write_text(json.dumps(saida, ensure_ascii=False, indent=2), encoding="utf-8")
    return saida


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--execucao", default="v2", help="subpasta de analise/relatorios com o perplexidade.json")
    print(json.dumps(main(parser.parse_args().execucao), ensure_ascii=False, indent=2))
