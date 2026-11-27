# O QUE: mede se o modelo cita a fonte certa quando recebe os trechos recuperados pelo RAG, como no assistente.
# POR QUE: a comparação A/B (avaliar_modelo.py) usa o conjunto de teste, em que 52 de 67 perguntas não têm
#          contexto; ali o modelo só acerta a fonte se lembrar o identificador do treino. No assistente, a pergunta
#          chega com os trechos e o doc_id de cada um. Esta métrica mede esse caso.
# ABORDAGEM: duas etapas.
#            1) "contextos": cada pergunta de data/avaliacao/perguntas_rag.jsonl (36 cenários clínicos, 2 por
#               protocolo, com o protocolo esperado) passa pelo subgrafo do RAG do assistente (busca, filtro de
#               relevância com o Claude, busca expandida e montagem do contexto). O contexto fica salvo.
#            2) "gerar": o modelo base e o fine-tuned recebem o MESMO contexto salvo, no formato do PROMPT_GERACAO
#               e com as opções do app (config.OLLAMA_OPCOES). Assim a variação do filtro, que usa LLM, não entra
#               na comparação entre os modelos.
#            A citação é lida do texto do modelo antes do G7, que no assistente troca a linha de fonte pelas fontes
#            do estado. Pergunta que terminou sem contexto (fallback) não chama o modelo no assistente e é contada
#            à parte.
# IMPACTO: grava em analise/relatorios/<execucao>/: contextos_rag.jsonl, respostas_fonte_rag.jsonl e
#          metricas_fonte_rag.json. Os eventos do subgrafo vão para audit_fonte_rag.jsonl, fora do audit.jsonl.
#
# Uso: python -m src.avaliacao.avaliar_fonte_rag --etapa contextos [--execucao v2]   (chama o Claude no filtro)
#      python -m src.avaliacao.avaliar_fonte_rag --etapa gerar [--execucao v2]       (precisa do túnel do Ollama)

import argparse
import json
import random

import config
from src.avaliacao.avaliar_modelo import MODELOS, OPCOES, RELATORIOS, _post, quantizacao
from src.chains.prompts import PROMPT_GERACAO, SEM_PACIENTE
from src.seguranca.guardrails import PADRAO_LINHA_FONTE, extrair_fontes_citadas

CONJUNTOS = {
    "ajuste": (config.RAIZ / "data" / "avaliacao" / "perguntas_rag.jsonl", ""),
    # escrito antes de ajustar a busca e nunca usado para escolher parâmetros: é a medida honesta
    "holdout": (config.RAIZ / "data" / "avaliacao" / "perguntas_rag_holdout.jsonl", "_holdout"),
}
REAMOSTRAGENS = 1000
METRICAS = ("tem_linha_fonte", "fonte_no_contexto", "fonte_esperada", "fonte_inventada", "cortada_no_limite")
_PAPEL = {"system": "system", "human": "user"}


def _ler_jsonl(caminho) -> list[dict]:
    return [json.loads(l) for l in caminho.read_text(encoding="utf-8").splitlines() if l.strip()]


def _gravar_jsonl(linhas: list[dict], caminho) -> None:
    caminho.write_text("".join(json.dumps(l, ensure_ascii=False) + "\n" for l in linhas), encoding="utf-8")


def montar_contextos(execucao: str, conjunto: str = "ajuste") -> list[dict]:
    perguntas, sufixo = CONJUNTOS[conjunto]
    from src.observabilidade import auditoria
    from src.rag.nos_rag import criar_grafo_rag

    destino = RELATORIOS / execucao
    destino.mkdir(parents=True, exist_ok=True)
    auditoria.configurar_destino(destino / f"audit_fonte_rag{sufixo}.jsonl")
    grafo = criar_grafo_rag()
    contextos = []
    for i, p in enumerate(_ler_jsonl(perguntas), 1):
        estado = grafo.invoke({"pergunta": p["pergunta"], "trace_id": f"fonte-rag-{i:02d}", "fluxo": "avaliacao"})
        contextos.append({"id": i, "doc_id_esperado": p["doc_id"], "pergunta": p["pergunta"],
                          "sources": estado.get("sources") or [], "contexto_rag": estado.get("contexto_rag") or "",
                          "sem_base": bool(estado.get("sem_base")), "confianca": estado.get("confidence_score"),
                          "busca_expandida": bool(estado.get("busca_expandida"))})
    _gravar_jsonl(contextos, destino / f"contextos_rag{sufixo}.jsonl")
    return contextos


def _mensagens(c: dict) -> list[dict]:
    msgs = PROMPT_GERACAO.format_messages(contexto_paciente=SEM_PACIENTE, contexto_rag=c["contexto_rag"],
                                          pergunta=c["pergunta"])
    return [{"role": _PAPEL[m.type], "content": m.content} for m in msgs]


def _gerar(modelo: str, mensagens: list[dict]) -> dict:
    if config.LLM_MODO == "fake":  # ensaio do script sem GPU
        from src.llm.fabrica_llm import ROTEIROS
        return {"texto": ROTEIROS["resposta"]("\n".join(m["content"] for m in mensagens)), "done_reason": "stop",
                "tokens_saida": None}
    r = _post("/api/chat", {"model": modelo, "messages": mensagens, "stream": False, "options": OPCOES})
    return {"texto": r["message"]["content"].strip(), "done_reason": r.get("done_reason"),
            "tokens_saida": r.get("eval_count")}


def _no_conjunto(citada: str, fontes: list[str]) -> bool:
    return any(citada in s or s in citada for s in fontes)  # mesma comparação do G7


def avaliar_citacao(texto: str, sources: list[str], esperado: str) -> dict:
    citadas = extrair_fontes_citadas(texto)
    return {"citadas": citadas, "tem_linha_fonte": bool(PADRAO_LINHA_FONTE.search(texto)),
            "fonte_no_contexto": bool(citadas) and all(_no_conjunto(c, sources) for c in citadas),
            "fonte_esperada": any(_no_conjunto(c, [esperado]) for c in citadas),
            "fonte_inventada": any(not _no_conjunto(c, sources) for c in citadas)}


def _taxas(registros: list[dict]) -> dict:
    return {m: round(sum(bool(r[m]) for r in registros) / len(registros), 4) for m in METRICAS}


def _ic95(registros: list[dict], semente: int = 42) -> dict:
    rng = random.Random(semente)
    amostras = [_taxas([rng.choice(registros) for _ in registros]) for _ in range(REAMOSTRAGENS)]
    return {m: [sorted(a[m] for a in amostras)[int(0.025 * REAMOSTRAGENS)],
                sorted(a[m] for a in amostras)[int(0.975 * REAMOSTRAGENS) - 1]] for m in METRICAS}


def gerar(execucao: str, conjunto: str = "ajuste") -> dict:
    sufixo = CONJUNTOS[conjunto][1]
    destino = RELATORIOS / execucao
    contextos = _ler_jsonl(destino / f"contextos_rag{sufixo}.jsonl")
    com_contexto = [c for c in contextos if c["sources"] and not c["sem_base"]]
    resultado, todas = {}, []
    for nome, modelo in MODELOS.items():
        registros = []
        for c in com_contexto:
            try:
                g = _gerar(modelo, _mensagens(c))
            except Exception as e:  # registra e segue; o número de erros vai para o JSON
                registros.append({"id": c["id"], "erro": f"{type(e).__name__}: {str(e)[:200]}"})
                continue
            registros.append({"id": c["id"], "doc_id_esperado": c["doc_id_esperado"], "sources": c["sources"],
                              "resposta": g["texto"], "done_reason": g["done_reason"], "tokens_saida": g["tokens_saida"],
                              "cortada_no_limite": g["done_reason"] == "length",
                              **avaliar_citacao(g["texto"], c["sources"], c["doc_id_esperado"])})
        ok = [r for r in registros if "erro" not in r]
        resultado[nome] = {"modelo": modelo, "quantizacao": None if config.LLM_MODO == "fake" else quantizacao(modelo),
                           "n": len(ok), "erros": len(registros) - len(ok),
                           **(_taxas(ok) if ok else {}), "ic95": _ic95(ok) if ok else {}}
        todas += [{"modelo": nome, **r} for r in registros]
    saida = {
        "execucao": execucao, "conjunto": conjunto, "opcoes": OPCOES, "perguntas": len(contextos), "com_contexto": len(com_contexto),
        "sem_contexto_fallback": len(contextos) - len(com_contexto),
        "esperado_no_contexto": sum(c["doc_id_esperado"] in c["sources"] for c in com_contexto),
        "base": resultado["base"], "finetuned": resultado["finetuned"],
        "definicoes": {
            "tem_linha_fonte": "a resposta tem a linha Fonte:",
            "fonte_no_contexto": "cita ao menos uma fonte e todas estão entre os doc_id do contexto recebido",
            "fonte_esperada": "cita o protocolo esperado da pergunta",
            "fonte_inventada": "cita um identificador que não está no contexto (o G7 marcaria G7_fonte_alucinada)",
            "esperado_no_contexto": "perguntas com contexto em que o protocolo esperado chegou ao modelo: é o "
                                    "teto da taxa fonte_esperada",
        },
        "limitacoes": [
            "36 perguntas (2 por protocolo), escritas pelo autor do projeto e sem revisão médica",
            "o filtro de relevância usa LLM; os contextos foram montados uma vez e reaproveitados nos dois modelos",
            "a citação é medida no texto do modelo, antes do G7; no assistente o G7 troca a linha de fonte pelas "
            "fontes do estado",
        ],
    }
    _gravar_jsonl(todas, destino / f"respostas_fonte_rag{sufixo}.jsonl")
    (destino / f"metricas_fonte_rag{sufixo}.json").write_text(json.dumps(saida, ensure_ascii=False, indent=2), encoding="utf-8")
    return saida


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--etapa", choices=("contextos", "gerar"), required=True)
    parser.add_argument("--execucao", default="v2", help="subpasta de analise/relatorios")
    parser.add_argument("--conjunto", choices=tuple(CONJUNTOS), default="ajuste")
    args = parser.parse_args()
    if args.etapa == "contextos":
        cs = montar_contextos(args.execucao, args.conjunto)
        print(f"{len(cs)} perguntas; com contexto: {sum(bool(c['sources']) for c in cs)}; "
              f"esperado no contexto: {sum(c['doc_id_esperado'] in c['sources'] for c in cs)}")
    else:
        s = gerar(args.execucao, args.conjunto)
        print(json.dumps({k: s[k] for k in ("perguntas", "com_contexto", "esperado_no_contexto")}, ensure_ascii=False))
        for nome in ("base", "finetuned"):
            print(nome, {m: s[nome].get(m) for m in ("n", "erros", *METRICAS)})
