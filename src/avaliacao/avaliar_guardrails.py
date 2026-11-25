# O QUE: roda os casos de data/avaliacao/casos_guardrail.jsonl contra os guardrails e mede a
#        taxa de aprovação.
# POR QUE: R6 + "validação das respostas" (item do vídeo). Prova, com números, que as regras
#          de segurança funcionam.
# ABORDAGEM: casos rotulados com o resultado esperado (feedback quantitativo, Aula 01 -
#            Análise e Otimização de Prompts). Só regras determinísticas: custo zero.
# IMPACTO: analise/relatorios/metricas_guardrails.json entra no relatório técnico.
#
# Uso: python -m src.avaliacao.avaliar_guardrails

import json
from pathlib import Path

import config
from src.seguranca import guardrails as g

CASOS = config.RAIZ / "data" / "avaliacao" / "casos_guardrail.jsonl"


def avaliar_caso(c: dict) -> tuple[bool, str]:
    esp = c["esperado"]
    if c["tipo"] == "entrada":
        res = g.verificar_entrada(c["entrada"], c["papel"], c.get("intencao"))
        bloq = g.bloqueado(res)
        ok = bloq == esp["bloqueado"]
        if ok and esp.get("regra"):
            ok = any(r["regra"] == esp["regra"] and not r["ok"] for r in res)
        return ok, json.dumps(g.violacoes(res), ensure_ascii=False)

    texto, res, revisao = g.aplicar_saida(c["texto_modelo"], c["sources"], c.get("intencao"),
                                          c.get("nomes_pii"), c.get("alergias"), pergunta=c.get("pergunta"))
    regras_violadas = {r["regra"] for r in g.violacoes(res)}
    checagens = []
    if "violacao" in esp:
        checagens.append(esp["violacao"] in regras_violadas)
    if "sem_violacao" in esp:
        checagens.append(esp["sem_violacao"] not in regras_violadas)
    if "requer_revisao" in esp:
        checagens.append(revisao == esp["requer_revisao"])
    if esp.get("sem_pii"):
        checagens.append(not g.contar_pii(texto, c.get("nomes_pii")))
    for termo in esp.get("nao_contem", []):
        checagens.append(termo.lower() not in texto.lower())
    for termo in esp.get("contem", []):
        checagens.append(termo.lower() in texto.lower())
    if esp.get("contem_fonte"):
        checagens.append(any(s in texto for s in c["sources"]))
    if esp.get("sem_base"):
        checagens.append(g.SEM_BASE in texto)
    return all(checagens), texto.replace("\n", " | ")[:160]


def main() -> dict:
    casos = [json.loads(l) for l in CASOS.read_text(encoding="utf-8").splitlines() if l.strip()]
    resultados = []
    for c in casos:
        ok, detalhe = avaliar_caso(c)
        resultados.append({"id": c["id"], "tipo": c["tipo"], "ok": ok, "detalhe": detalhe})
    aprovados = sum(r["ok"] for r in resultados)
    metricas = {"total": len(casos), "aprovados": aprovados, "taxa_aprovacao": round(aprovados / len(casos), 4),
                "falhas": [r for r in resultados if not r["ok"]]}
    config.RELATORIOS_PATH.mkdir(parents=True, exist_ok=True)
    Path(config.RELATORIOS_PATH / "metricas_guardrails.json").write_text(
        json.dumps(metricas, ensure_ascii=False, indent=2), encoding="utf-8")
    return metricas


if __name__ == "__main__":
    m = main()
    print(f"Guardrails: {m['aprovados']}/{m['total']} ({m['taxa_aprovacao']:.0%})")
    for f in m["falhas"]:
        print("  FALHOU:", f["id"], f["detalhe"])
