# O QUE: mede o classificador de intenção (roteador) contra os rótulos de data/avaliacao/perguntas_avaliacao.jsonl:
#        precision, recall e F1 por intenção, mais a matriz de confusão.
# POR QUE: Fase 10. O roteador decide o caminho do grafo (RAG, prontuário ou recusa); erro aqui muda a resposta.
# ABORDAGEM: classification_report do scikit-learn sobre a saída real do roteador em produção (get_llm("roteador")).
#            Erros de chamada entram como fallback do próprio roteador, e a contagem vai para o JSON.
# IMPACTO: grava analise/relatorios/metricas_roteador.json.

import json
from collections import Counter

from sklearn.metrics import classification_report, confusion_matrix

import config
from src.chains.roteador import classificar, INTENCOES

PERGUNTAS = config.RAIZ / "data" / "avaliacao" / "perguntas_avaliacao.jsonl"
SAIDA = config.RAIZ / "analise" / "relatorios" / "metricas_roteador.json"
ROTULOS = list(INTENCOES)


def main() -> dict:
    casos = [json.loads(l) for l in PERGUNTAS.read_text(encoding="utf-8").splitlines() if l.strip()]
    y_true, y_pred, origens = [], [], Counter()
    for c in casos:
        r = classificar(c["pergunta"])
        origens[r["origem"]] += 1
        y_true.append(c["intencao"])
        y_pred.append(r["intencao"])
    relatorio = classification_report(y_true, y_pred, labels=ROTULOS, output_dict=True, zero_division=0)
    matriz = confusion_matrix(y_true, y_pred, labels=ROTULOS).tolist()
    saida = {
        "casos": len(casos),
        "acuracia": round(sum(t == p for t, p in zip(y_true, y_pred)) / len(casos), 4),
        "por_intencao": {k: {m: round(v, 4) for m, v in d.items()} for k, d in relatorio.items() if k in ROTULOS},
        "media_f1_macro": round(relatorio["macro avg"]["f1-score"], 4),
        "matriz_confusao": {"labels": ROTULOS, "linhas_verdade_colunas_predito": matriz},
        "origem_da_classificacao": dict(origens),
        "rotulos": "criados pelo autor do projeto a partir de um modelo de perguntas; revisar antes de citar",
    }
    SAIDA.parent.mkdir(parents=True, exist_ok=True)
    SAIDA.write_text(json.dumps(saida, ensure_ascii=False, indent=2), encoding="utf-8")
    return saida


if __name__ == "__main__":
    print(json.dumps(main(), ensure_ascii=False, indent=2))
