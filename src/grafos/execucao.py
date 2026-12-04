# O QUE: execução dos grafos compilados com checkpointer: rodar até o fim ou até a pausa de revisão,
#        retomar com a decisão do médico e fechar o trace de auditoria.
# POR QUE: os dois fluxos pausam do mesmo jeito (interrupt_before=["revisao_humana"]) e precisam da
#          mesma disciplina: validar a decisão antes de mexer no estado, gravar data/hora e autor,
#          e só chamar finalizar_trace quando o grafo realmente terminou.
# ABORDAGEM: invoke(entrada, config) roda; get_state(config).next diz se parou antes da revisão;
#            update_state(config, {"decisao_humana", "verificada_por_humano"}) + invoke(None, config)
#            retoma. Os acumuladores de auditoria ficam na memória do processo, então pausa e
#            retomada precisam acontecer no mesmo processo (é o caso da CLI).
# IMPACTO: grafo_assistente.perguntar/decidir e grafo_atendimento.iniciar_atendimento/decidir.

from datetime import datetime

from src.observabilidade import langsmith_rastreio
from src.observabilidade.auditoria import finalizar_trace
from src.seguranca.revisao_humana import validar_decisao

NO_REVISAO = "revisao_humana"


def config_thread(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}}


def _invocar(app, entrada, cfg: dict, trace_id: str) -> None:
    """app.invoke com o tracer do LangSmith quando ligado (só aqui; get_state/update_state ficam sem)."""
    cfg = langsmith_rastreio.anexar(cfg, nome=app.get_name(), trace_id=trace_id,
                                     thread_id=cfg["configurable"]["thread_id"])
    try:
        app.invoke(entrada, cfg)
    finally:
        langsmith_rastreio.descarregar()


def pausado(app, thread_id: str) -> bool:
    """True se o thread está parado esperando a revisão humana."""
    return NO_REVISAO in (app.get_state(config_thread(thread_id)).next or ())


def _resultado(app, thread_id: str, trace_id: str) -> dict:
    snap = app.get_state(config_thread(thread_id))
    estado = dict(snap.values)
    estado["pausado"] = NO_REVISAO in (snap.next or ())
    if not estado["pausado"]:
        status = "erro" if estado.get("erro") else (estado.get("etapa_atual") or "concluido")
        estado["resumo_trace"] = finalizar_trace(trace_id, status=status, decisao_humana=estado.get("decisao_humana"))
    return estado


def _falha(trace_id: str, thread_id: str, exc: Exception, decisao: dict | None = None) -> dict:
    erro = f"{type(exc).__name__}: {exc}"
    return {"trace_id": trace_id, "thread_id": thread_id, "pausado": False, "etapa_atual": "erro", "erro": erro,
            "resposta_final": f"Não foi possível concluir: {erro}",
            "resumo_trace": finalizar_trace(trace_id, status="erro", decisao_humana=decisao)}


def executar(app, entrada: dict, *, thread_id: str, trace_id: str) -> dict:
    """Roda o grafo com a entrada. Devolve o estado + "pausado" (+ "resumo_trace" se terminou)."""
    try:
        _invocar(app, entrada, config_thread(thread_id), trace_id)
    except Exception as exc:  # o nó que falhou já gravou o evento de erro no audit.jsonl
        return _falha(trace_id, thread_id, exc)
    return _resultado(app, thread_id, trace_id)


def retomar_com_decisao(app, *, thread_id: str, acao: str, revisor_id: int, texto: str | None = None,
                        motivo: str | None = None) -> dict:
    """Registra a decisão do médico e retoma o grafo parado em revisao_humana.

    Levanta RuntimeError se não houver revisão pendente e ValueError/PermissionError se a decisão
    for inválida; nesses casos o estado do thread não é alterado (dá para tentar de novo).
    """
    cfg = config_thread(thread_id)
    snap = app.get_state(cfg)
    if NO_REVISAO not in (snap.next or ()):
        raise RuntimeError(f"Nenhuma revisão pendente no thread {thread_id}.")
    decisao = {"acao": acao, "revisor_id": revisor_id, "texto": texto, "motivo": motivo,
               "em": datetime.now().isoformat(timespec="seconds")}
    validar_decisao(decisao)
    trace_id = snap.values["trace_id"]
    app.update_state(cfg, {"decisao_humana": decisao, "verificada_por_humano": True})
    try:
        _invocar(app, None, cfg, trace_id)
    except Exception as exc:
        return _falha(trace_id, thread_id, exc, decisao)
    return _resultado(app, thread_id, trace_id)
