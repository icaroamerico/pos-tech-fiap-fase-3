# O QUE: diagnóstico das respostas do modelo fine-tuned que pararam no limite de tokens no A/B.
# POR QUE: no A/B da v2, 22 de 67 respostas do fine-tuned repetiram a mesma expressão até o limite de
#          1024 tokens e terminaram sem a linha Fonte:. É preciso saber se a causa está na decodificação
#          (resolvível com penalidade de repetição no Modelfile) ou no próprio modelo (pede novo treino).
# ABORDAGEM: cada pergunta cortada no A/B é gerada de novo duas vezes com a mesma semente: uma com as opções
#            da primeira comparação, sem penalidade (controle), e outra com repeat_penalty e repeat_last_n. Com a semente fixa, só a penalidade
#            muda entre as duas. O controle mostra se a repetição se reproduz; sem ele, a variação normal entre
#            execuções pareceria efeito da penalidade. Há um prazo máximo para a instância não ficar ligada à toa.
# IMPACTO: grava analise/relatorios/<execucao>/diagnostico_repeticao.json. Não altera o Modelfile nem as
#          métricas do A/B.
#
# Uso: python -m src.avaliacao.diagnostico_repeticao [--execucao v2] [--limite-min 14]

import argparse
import json
import re
import time
from collections import Counter

import config
from src.avaliacao.avaliar_modelo import FONTE, RELATORIOS, TESTE, _post

SEMENTE = 42
# Opções da primeira comparação da v2, a que teve as respostas em loop (sem penalidade de repetição). Ficam
# escritas aqui, e não lidas de config.OLLAMA_OPCOES, porque o controle precisa continuar sem a penalidade.
OPCOES_AB = {"temperature": 0.2, "num_predict": 1024}
RESPOSTAS_AB = "respostas_ab_sem_penalidade.jsonl"
CONFIGURACOES = {
    "controle": {**OPCOES_AB, "seed": SEMENTE},
    "penalidade": {**OPCOES_AB, "seed": SEMENTE, "repeat_penalty": 1.15, "repeat_last_n": 128},
}


def maior_repeticao(texto: str) -> int:
    """Quantas vezes a sequência de 3 palavras mais frequente aparece. Texto em loop dá valores altos."""
    palavras = re.findall(r"\w+", texto.lower())
    trigramas = Counter(zip(palavras, palavras[1:], palavras[2:]))
    return max(trigramas.values()) if trigramas else 0


def gerar(modelo: str, mensagens: list[dict], opcoes: dict) -> dict:
    r = _post("/api/chat", {"model": modelo, "messages": mensagens, "stream": False, "options": opcoes})
    texto = r["message"]["content"].strip()
    return {"done_reason": r.get("done_reason"), "tokens_saida": r.get("eval_count"),
            "tem_fonte": bool(FONTE.search(texto)), "maior_repeticao_trigrama": maior_repeticao(texto),
            "inicio": texto[:200]}


def main(execucao: str = "v2", limite_min: float = 14.0) -> dict:
    linhas = (RELATORIOS / execucao / RESPOSTAS_AB).read_text(encoding="utf-8").splitlines()
    respostas = [json.loads(l) for l in linhas if l.strip()]
    cortadas = [r["id"] for r in respostas if r["modelo"] == "finetuned" and r.get("done_reason") == "length"]
    exemplos = {e["id"]: e for e in (json.loads(l) for l in TESTE.read_text(encoding="utf-8").splitlines() if l.strip())}
    modelo = config.LLM_FINETUNED_MODEL
    prazo = time.time() + limite_min * 60
    casos = []
    for id_ in cortadas:
        if time.time() > prazo:
            break
        ex = exemplos[id_]
        caso = {"id": id_, "tipo": ex.get("tipo"), "com_contexto": ex.get("com_contexto")}
        for nome, opcoes in CONFIGURACOES.items():
            caso[nome] = gerar(modelo, ex["messages"][:-1], opcoes)
        casos.append(caso)
    resumo = {nome: {"cortadas_no_limite": sum(c[nome]["done_reason"] == "length" for c in casos),
                     "com_fonte": sum(c[nome]["tem_fonte"] for c in casos)} for nome in CONFIGURACOES}
    saida = {
        "execucao": execucao, "modelo": modelo, "perguntas_cortadas_no_ab": len(cortadas),
        "perguntas_testadas": len(casos), "configuracoes": CONFIGURACOES, "resumo": resumo,
        "limitacoes": [
            "só as perguntas cortadas no A/B foram testadas; o efeito da penalidade nas respostas que "
            "terminaram normalmente não foi medido",
            "não dá para separar o efeito da quantização Q4_K_M: o GGUF f16 foi apagado depois da conversão",
        ],
        "casos": casos,
    }
    (RELATORIOS / execucao / "diagnostico_repeticao.json").write_text(
        json.dumps(saida, ensure_ascii=False, indent=2), encoding="utf-8")
    return saida


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--execucao", default="v2", help=f"subpasta de analise/relatorios com o {RESPOSTAS_AB}")
    parser.add_argument("--limite-min", type=float, default=14.0, help="prazo máximo da execução, em minutos")
    args = parser.parse_args()
    s = main(args.execucao, args.limite_min)
    print(json.dumps({k: s[k] for k in ("perguntas_cortadas_no_ab", "perguntas_testadas", "resumo")},
                     ensure_ascii=False, indent=2))
