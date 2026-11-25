# O QUE: trilha de auditoria em JSONL: um evento por nó executado (ordem, latência, modelo,
#        tokens, fontes, guardrails, decisão humana) + evento de início e de resumo por trace.
# POR QUE: R7 ("logging detalhado para rastreamento e auditoria"). Para cada pergunta o log
#          responde: de onde veio o input, por quais nós passou e em que ordem, quanto tempo
#          levou e quantos tokens gastou.
# ABORDAGEM: decorator monitor_node_execution da LangGraph Aula 02 ("BOAS PRÁTICAS E PADRÕES
#            AVANÇADOS"), trocando logger.info por uma linha JSON em arquivo. O nó em execução
#            fica num ContextVar para o callback de LLM (callbacks.py) saber a quem atribuir os tokens.
# IMPACTO: os nós dos grafos (Fase 7) são decorados com @monitor_node_execution; scripts/ver_trace.py
#          lê este arquivo; exemplos curados vão para analise/logs/exemplos/ (Fase 11).

import json
import time
import uuid
from contextvars import ContextVar
from datetime import datetime
from functools import wraps
from pathlib import Path

import config
from src.data_prep.anonimizacao import anonimizar

# Nó em execução (lido pelo callback de LLM).
NO_ATUAL: ContextVar[dict | None] = ContextVar("NO_ATUAL", default=None)

# Acumulador por trace (processo único, CLI local): ordem dos nós, tokens, fontes, início.
_TRACES: dict[str, dict] = {}
_CAMINHO_LOG: Path = config.AUDIT_LOG_PATH


def configurar_destino(caminho: Path | str) -> None:
    """Troca o arquivo de log (usado nos testes)."""
    global _CAMINHO_LOG
    _CAMINHO_LOG = Path(caminho)


def novo_trace_id() -> str:
    return uuid.uuid4().hex[:12]


def _escrever(evento: dict) -> None:
    _CAMINHO_LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(_CAMINHO_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(evento, ensure_ascii=False, default=str) + "\n")


def _agora() -> str:
    return datetime.now().isoformat(timespec="milliseconds")


def iniciar_trace(trace_id: str, *, thread_id: str, usuario_id: int | None, papel: str, fluxo: str,
                  origem_input: str, pergunta: str = "", paciente_id: int | None = None) -> None:
    """Evento 'inicio': de onde veio o input. A pergunta é gravada ANONIMIZADA (nunca PII no log)."""
    _TRACES[trace_id] = {"inicio": time.perf_counter(), "ordem": 0, "caminho": [], "tokens_in": 0,
                         "tokens_out": 0, "fontes": set(), "modelos": set(), "violacoes": []}
    _escrever({"evento": "inicio", "timestamp": _agora(), "trace_id": trace_id, "thread_id": thread_id,
               "usuario_id": usuario_id, "papel": papel, "fluxo": fluxo, "origem_input": origem_input,
               "pergunta": anonimizar(pergunta), "paciente_id": paciente_id})


def registrar_llm(trace_id: str, modelo: str | None, tokens_in: int | None, tokens_out: int | None) -> None:
    """Chamado pelo callback ao fim de cada chamada de LLM (soma no trace)."""
    acc = _TRACES.get(trace_id)
    if acc is None:
        return
    acc["tokens_in"] += tokens_in or 0
    acc["tokens_out"] += tokens_out or 0
    if modelo:
        acc["modelos"].add(modelo)


def monitor_node_execution(func):
    """Decorator de nó LangGraph: grava um evento por execução, com ordem sequencial no trace."""

    @wraps(func)
    def wrapper(state: dict) -> dict:
        trace_id = state.get("trace_id", "sem-trace")
        acc = _TRACES.setdefault(trace_id, {"inicio": time.perf_counter(), "ordem": 0, "caminho": [], "tokens_in": 0,
                                            "tokens_out": 0, "fontes": set(), "modelos": set(), "violacoes": []})
        acc["ordem"] += 1
        acc["caminho"].append(func.__name__)  # ordem de início (um nó com subgrafo vem antes dos nós internos)
        ctx ={"trace_id": trace_id, "no": func.__name__, "modelo": None, "tokens_in": None, "tokens_out": None}
        token = NO_ATUAL.set(ctx)
        inicio = time.perf_counter()
        evento = {"evento": "no", "timestamp": _agora(), "trace_id": trace_id, "thread_id": state.get("thread_id"),
                  "usuario_id": state.get("usuario_id"), "papel": state.get("papel"), "fluxo": state.get("fluxo"),
                  "ordem": acc["ordem"], "no": func.__name__, "input_keys": sorted(state.keys())}
        try:
            resultado = func(state) or {}
            # Nó que captura a própria exceção e devolve {"erro": ...} também conta como erro.
            erro = resultado.get("erro")
            evento.update(status="erro" if erro else "sucesso", output_keys=sorted(resultado.keys()), erro=erro or None)
            return resultado
        except Exception as exc:
            resultado = {}
            evento.update(status="erro", output_keys=[], erro=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            NO_ATUAL.reset(token)
            fontes = resultado.get("sources") or []
            violacoes = [v for v in resultado.get("violacoes_guardrail") or [] if not v.get("ok", False)]
            evento.update(latencia_ms=round((time.perf_counter() - inicio) * 1000, 1), modelo=ctx["modelo"],
                          tokens_in=ctx["tokens_in"], tokens_out=ctx["tokens_out"], fontes=fontes,
                          guardrails=violacoes, decisao_humana=resultado.get("decisao_humana"))
            acc["fontes"].update(fontes)
            acc["violacoes"].extend(violacoes)
            _escrever(evento)

    return wrapper


def finalizar_trace(trace_id: str, status: str = "concluido", decisao_humana: dict | None = None) -> dict:
    """Evento 'resumo': tempo total, tokens totais, caminho em ordem, fontes e decisão humana."""
    acc = _TRACES.pop(trace_id, None)
    if acc is None:
        return {}
    resumo = {"evento": "resumo", "timestamp": _agora(), "trace_id": trace_id, "status": status,
              "tempo_total_ms": round((time.perf_counter() - acc["inicio"]) * 1000, 1),
              "tokens_in": acc["tokens_in"], "tokens_out": acc["tokens_out"],
              "tokens_total": acc["tokens_in"] + acc["tokens_out"], "caminho": acc["caminho"],
              "modelos": sorted(acc["modelos"]), "fontes": sorted(acc["fontes"]),
              "violacoes_guardrail": [v["regra"] for v in acc["violacoes"]], "decisao_humana": decisao_humana}
    _escrever(resumo)
    return resumo


def ler_eventos(trace_id: str | None = None, caminho: Path | str | None = None) -> list[dict]:
    """Lê o JSONL; sem trace_id devolve os eventos do último trace iniciado."""
    caminho = Path(caminho or _CAMINHO_LOG)
    if not caminho.exists():
        return []
    eventos = [json.loads(l) for l in caminho.read_text(encoding="utf-8").splitlines() if l.strip()]
    if trace_id is None:
        inicios = [e["trace_id"] for e in eventos if e["evento"] == "inicio"]
        if not inicios:
            return []
        trace_id = inicios[-1]
    return [e for e in eventos if e["trace_id"] == trace_id]
