# O QUE: testa a trilha de auditoria (Fase 9) num grafo LangGraph mínimo com LLM fake.
# POR QUE: aceite da Fase 9: nós em ordem, latência, modelo e tokens no nó de LLM, guardrails,
#          decisão humana e pergunta sem PII no log.

from typing import TypedDict

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult
from langgraph.graph import END, StateGraph

from src.observabilidade import auditoria
from src.observabilidade.callbacks import HANDLER
from src.observabilidade.ver_trace import formatar


class Estado(TypedDict, total=False):
    trace_id: str
    thread_id: str
    usuario_id: int
    papel: str
    fluxo: str
    pergunta: str
    resposta: str
    sources: list
    violacoes_guardrail: list
    decisao_humana: dict


@pytest.fixture()
def log(tmp_path):
    caminho = tmp_path / "audit.jsonl"
    auditoria.configurar_destino(caminho)
    yield caminho


def _grafo(llm):
    @auditoria.monitor_node_execution
    def classificar(state):
        return {"fluxo": "A"}

    @auditoria.monitor_node_execution
    def gerar_resposta(state):
        return {"resposta": llm.invoke(state["pergunta"]).content, "sources": ["PROT-INFE-003"]}

    @auditoria.monitor_node_execution
    def guardrail_saida(state):
        return {"violacoes_guardrail": [{"regra": "G5", "ok": False, "detalhe": "reescrito"}, {"regra": "G8", "ok": True}],
                "decisao_humana": {"acao": "aprovar", "revisor_id": 1}}

    g = StateGraph(Estado)
    for n in (classificar, gerar_resposta, guardrail_saida):
        g.add_node(n.__name__, n)
    g.set_entry_point("classificar")
    g.add_edge("classificar", "gerar_resposta")
    g.add_edge("gerar_resposta", "guardrail_saida")
    g.add_edge("guardrail_saida", END)
    return g.compile()


def test_trace_completo_em_ordem(log):
    llm = FakeListChatModel(responses=["Hidratação e analgesia."], callbacks=[HANDLER])
    tid = auditoria.novo_trace_id()
    auditoria.iniciar_trace(tid, thread_id="t1", usuario_id=1, papel="medico", fluxo="A", origem_input="cli",
                            pergunta="Paciente CPF 123.456.789-09 com sinusite, o que fazer?", paciente_id=1)
    _grafo(llm).invoke({"trace_id": tid, "thread_id": "t1", "usuario_id": 1, "papel": "medico", "pergunta": "sinusite?"})
    resumo = auditoria.finalizar_trace(tid, decisao_humana={"acao": "aprovar"})

    eventos = auditoria.ler_eventos(tid, log)
    inicio, nos = eventos[0], [e for e in eventos if e["evento"] == "no"]
    assert inicio["evento"] == "inicio" and "123.456.789-09" not in inicio["pergunta"] and "[CPF]" in inicio["pergunta"]
    assert [e["no"] for e in nos] == ["classificar", "gerar_resposta", "guardrail_saida"]
    assert [e["ordem"] for e in nos] == [1, 2, 3]
    assert all(e["latencia_ms"] >= 0 and e["status"] == "sucesso" for e in nos)
    assert nos[1]["modelo"] and nos[0]["modelo"] is None          # modelo só no nó que chamou o LLM
    assert nos[1]["fontes"] == ["PROT-INFE-003"]
    assert [v["regra"] for v in nos[2]["guardrails"]] == ["G5"]   # só violações
    assert nos[2]["decisao_humana"]["acao"] == "aprovar"
    assert resumo["caminho"] == ["classificar", "gerar_resposta", "guardrail_saida"]
    assert resumo["violacoes_guardrail"] == ["G5"] and resumo["fontes"] == ["PROT-INFE-003"]

    texto = formatar(eventos)
    assert "classificar → gerar_resposta → guardrail_saida" in texto and "G5" in texto


def test_tokens_quando_o_modelo_informa(log):
    tid = auditoria.novo_trace_id()
    auditoria.iniciar_trace(tid, thread_id="t", usuario_id=1, papel="medico", fluxo="A", origem_input="cli")
    ctx = {"trace_id": tid, "no": "gerar_resposta", "modelo": None, "tokens_in": None, "tokens_out": None}
    tok = auditoria.NO_ATUAL.set(ctx)
    from uuid import uuid4
    rid = uuid4()
    HANDLER.on_chat_model_start({}, [[]], run_id=rid, metadata={"ls_model_name": "claude-haiku-5-5"})
    msg = AIMessage(content="ok", usage_metadata={"input_tokens": 15, "output_tokens": 4, "total_tokens": 19})
    HANDLER.on_llm_end(LLMResult(generations=[[ChatGeneration(message=msg)]]), run_id=rid)
    auditoria.NO_ATUAL.reset(tok)
    assert ctx["modelo"] == "claude-haiku-5-5" and (ctx["tokens_in"], ctx["tokens_out"]) == (15, 4)
    assert auditoria.finalizar_trace(tid)["tokens_total"] == 19


def test_erro_no_no_e_registrado(log):
    @auditoria.monitor_node_execution
    def quebra(state):
        raise ValueError("falhou")

    with pytest.raises(ValueError):
        quebra({"trace_id": "x1"})
    ev = auditoria.ler_eventos("x1", log)[-1]
    assert ev["status"] == "erro" and "falhou" in ev["erro"]
