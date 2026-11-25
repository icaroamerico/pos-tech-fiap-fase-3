# O QUE: callback do LangChain que mede cada chamada de LLM (modelo, latência, tokens) e
#        atribui ao nó e ao trace em execução.
# POR QUE: R7 — o log precisa dizer "quantos tokens gastou" e com qual modelo, por nó.
# ABORDAGEM: BaseCallbackHandler (mesmo mecanismo do CallbackManager usado na Aula 05 -
#            Integração com LLM com StreamingStdOutCallbackHandler). Tokens vêm de
#            message.usage_metadata (Claude e Ollama preenchem; modelos fake devolvem None).
# IMPACTO: fabrica_llm (Fase 7) anexa HANDLER a todo LLM; auditoria.py grava os números.

import time
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult

from src.observabilidade import auditoria


class AuditoriaCallbackHandler(BaseCallbackHandler):
    def __init__(self):
        self._inicio: dict[UUID, tuple[float, dict | None, str | None]] = {}

    @staticmethod
    def _nome_modelo(serialized: dict | None, kwargs: dict) -> str | None:
        meta = kwargs.get("metadata") or {}
        params = kwargs.get("invocation_params") or {}
        return (meta.get("ls_model_name") or params.get("model") or params.get("model_name")
                or params.get("_type") or (serialized or {}).get("name"))

    def on_chat_model_start(self, serialized, messages, *, run_id: UUID, **kwargs):
        self._inicio[run_id] = (time.perf_counter(), auditoria.NO_ATUAL.get(), self._nome_modelo(serialized, kwargs))

    def on_llm_start(self, serialized, prompts, *, run_id: UUID, **kwargs):
        self._inicio[run_id] = (time.perf_counter(), auditoria.NO_ATUAL.get(), self._nome_modelo(serialized, kwargs))

    def on_llm_end(self, response: LLMResult, *, run_id: UUID, **kwargs):
        _, ctx, modelo = self._inicio.pop(run_id, (None, None, None))
        tokens_in = tokens_out = None
        try:
            uso = response.generations[0][0].message.usage_metadata
        except (AttributeError, IndexError):
            uso = None
        if uso:
            tokens_in, tokens_out = uso.get("input_tokens"), uso.get("output_tokens")
        elif response.llm_output and response.llm_output.get("usage"):
            u = response.llm_output["usage"]
            tokens_in, tokens_out = u.get("input_tokens"), u.get("output_tokens")
        if ctx is None:
            return
        ctx["modelo"] = modelo
        if tokens_in is not None or tokens_out is not None:
            ctx["tokens_in"] = (ctx["tokens_in"] or 0) + (tokens_in or 0)
            ctx["tokens_out"] = (ctx["tokens_out"] or 0) + (tokens_out or 0)
        auditoria.registrar_llm(ctx["trace_id"], modelo, tokens_in, tokens_out)

    def on_llm_error(self, error, *, run_id: UUID, **kwargs):
        self._inicio.pop(run_id, None)


HANDLER = AuditoriaCallbackHandler()
