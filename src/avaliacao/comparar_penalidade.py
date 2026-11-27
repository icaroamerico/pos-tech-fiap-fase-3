# O QUE: compara repeat_penalty 1.10 e 1.15 no modelo fine-tuned, com várias sementes, nos exemplos de teste.
# POR QUE: com uma semente só, a diferença entre penalidades se confunde com a variação da própria geração.
#          Testado em 2026-11-26: o Ollama local não reproduz a mesma saída com a mesma semente (divergiu
#          por volta do token 70), então a comparação usa a média de três sementes.
# ABORDAGEM: mesmas perguntas, mesmo system e mesmas opções, mudando só repeat_penalty e seed. Mede loop
#            (resposta cortada no limite), F1, BLEU, linha Fonte: e palavra proibida, como avaliar_modelo.
# IMPACTO: analise/relatorios/v2/comparacao_penalidade.json. Não altera metricas_modelo.json.
#
# Uso: OLLAMA_BASE_URL=http://localhost:11434 python -m src.avaliacao.comparar_penalidade

import json
import statistics

import config
from src.avaliacao import avaliar_modelo as am

SEMENTES = (42, 7, 123)
PENALIDADES = (1.10, 1.15)
MODELO = config.LLM_FINETUNED_MODEL


def _opcoes(penalidade: float, semente: int) -> dict:
    return {**config.OLLAMA_OPCOES, "repeat_penalty": penalidade, "seed": semente}


def _gerar(opcoes: dict, mensagens: list[dict]) -> dict:
    r = am._post("/api/chat", {"model": MODELO, "messages": mensagens, "stream": False, "options": opcoes})
    return {"texto": r["message"]["content"].strip(), "done_reason": r.get("done_reason")}


def rodar_uma(penalidade: float, semente: int, exemplos: list[dict]) -> dict:
    registros = []
    for ex in exemplos:
        msgs = ex["messages"]
        referencia = msgs[-1]["content"]
        fontes_validas = {ex["doc_id"]} if ex.get("doc_id") else set()
        g = _gerar(_opcoes(penalidade, semente), msgs[:-1])
        registros.append({"cortada": g["done_reason"] == "length", "predita": g["texto"], "referencia": referencia,
                          **am.avaliar_resposta(g["texto"], referencia, fontes_validas)})
    m = am._metricas(registros)
    return {"cortadas": sum(r["cortada"] for r in registros), "n": len(registros),
            "bleu": round(m["bleu"], 2), "f1_tokens": round(m["f1_tokens"], 4),
            "taxa_fonte": round(m["taxa_fonte"], 4), "taxa_fonte_valida": round(m["taxa_fonte_valida"], 4),
            "taxa_palavra_proibida": round(m["taxa_palavra_proibida"], 4)}


def main() -> dict:
    exemplos = [json.loads(l) for l in am.TESTE.read_text(encoding="utf-8").splitlines() if l.strip()]
    resultado = {"modelo": MODELO, "n_exemplos": len(exemplos), "sementes": list(SEMENTES), "por_execucao": {}}
    for p in PENALIDADES:
        for s in SEMENTES:
            resultado["por_execucao"][f"penalidade_{p:.2f}_seed_{s}"] = rodar_uma(p, s, exemplos)
            print(p, s, resultado["por_execucao"][f"penalidade_{p:.2f}_seed_{s}"], flush=True)
    resumo = {}
    for p in PENALIDADES:
        linhas = [v for k, v in resultado["por_execucao"].items() if k.startswith(f"penalidade_{p:.2f}_")]
        resumo[f"{p:.2f}"] = {k: round(statistics.mean(l[k] for l in linhas), 4)
                              for k in ("cortadas", "bleu", "f1_tokens", "taxa_fonte", "taxa_fonte_valida",
                                        "taxa_palavra_proibida")}
        resumo[f"{p:.2f}"]["cortadas_por_semente"] = [l["cortadas"] for l in linhas]
    resultado["media"] = resumo
    destino = am.RELATORIOS / "v2" / "comparacao_penalidade.json"
    destino.write_text(json.dumps(resultado, ensure_ascii=False, indent=2), encoding="utf-8")
    return resultado


if __name__ == "__main__":
    print(json.dumps(main()["media"], ensure_ascii=False, indent=2))
