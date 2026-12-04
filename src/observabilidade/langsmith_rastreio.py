# O QUE: envia o trace de cada execução dos grafos ao LangSmith com os dados pessoais mascarados.
# POR QUE: o LangSmith mostra numa interface web a árvore de nós, o tempo e os tokens de cada execução,
#          o mesmo conteúdo do /trace em forma navegável. O audit.jsonl continua sendo o registro
#          completo e local; para o LangSmith, nome, CPF, RG, telefone, e-mail, CEP, endereço e cartão
#          SUS saem da máquina já trocados por marcadores.
# ABORDAGEM: um LangChainTracer com Client(anonymizer=...) próprio, entregue só às duas chamadas
#            app.invoke de execucao.py. O anonimizador aplica as regex de anonimizacao.py e troca os
#            nomes de pacientes (completo, primeiro + último e primeiro nome) e de usuários (completo)
#            lidos do SQLite. LANGSMITH_TRACING e LANGCHAIN_TRACING_V2 ficam proibidas em config.py,
#            porque ligariam um segundo tracer do LangChain, sem anonimização, em toda chamada de LLM.
# IMPACTO: com RASTREIO_LANGSMITH desligado (padrão), obter_tracer() devolve None e nada muda: nenhum
#          callback extra, nenhuma chamada de rede. Ligado, cada execução vira uma árvore no projeto
#          LANGSMITH_PROJECT; a retomada depois da revisão humana aparece como segunda árvore, com o
#          mesmo trace_id nos metadados.

import re

import config
from src.data_prep.anonimizacao import TOKEN_NOME, anonimizar
from src.db.seed import conectar_db

TOKEN_USUARIO = "[USUARIO]"
# Profundidade máxima que o anonimizador percorre. As mensagens de LLM serializadas ficam em torno de
# 6 níveis; o estado dos grafos tem listas de dicionários. 40 cobre os dois com folga.
PROFUNDIDADE = 40

_estado: dict = {"tracer": None, "client": None}


def _variantes_paciente(nome: str) -> set[str]:
    partes = nome.split()
    variantes = {nome}
    if len(partes) >= 2:
        variantes.add(f"{partes[0]} {partes[-1]}")
    if partes and len(partes[0]) >= 3:
        variantes.add(partes[0])
    return variantes


def compilar_nomes(nomes_pacientes: list[str], nomes_usuarios: list[str]) -> list[tuple[re.Pattern, str]]:
    """Padrões de troca de nome, do mais longo ao mais curto, com borda de palavra."""
    pares: dict[str, str] = {}
    for nome in nomes_usuarios:
        pares[nome] = TOKEN_USUARIO
    for nome in nomes_pacientes:
        for variante in _variantes_paciente(nome):
            pares.setdefault(variante, TOKEN_NOME)
    ordem = sorted(pares, key=len, reverse=True)
    return [(re.compile(rf"(?<!\w){re.escape(v)}(?!\w)", re.IGNORECASE), pares[v]) for v in ordem]


def mascarar(texto: str, padroes_nomes: list[tuple[re.Pattern, str]]) -> str:
    texto = anonimizar(texto)
    for padrao, token in padroes_nomes:
        texto = padrao.sub(token, texto)
    return texto


def nomes_do_banco(caminho=None) -> tuple[list[str], list[str]]:
    con = conectar_db(caminho)
    try:
        pacientes = [r[0] for r in con.execute("SELECT nome FROM pacientes") if r[0]]
        usuarios = [r[0] for r in con.execute("SELECT nome FROM usuarios") if r[0]]
    finally:
        con.close()
    return pacientes, usuarios


def criar_anonimizador(padroes_nomes: list[tuple[re.Pattern, str]]):
    from langsmith.anonymizer import create_anonymizer

    return create_anonymizer(lambda texto, _caminho: mascarar(texto, padroes_nomes), max_depth=PROFUNDIDADE)


def ativar(session=None):
    """Cria o tracer anonimizado. `session` substitui a sessão HTTP (os testes usam uma sessão falsa)."""
    from langchain_core.tracers import LangChainTracer
    from langsmith import Client

    padroes = compilar_nomes(*nomes_do_banco())
    client = Client(anonymizer=criar_anonimizador(padroes), session=session)
    _estado["client"] = client
    _estado["tracer"] = LangChainTracer(client=client, project_name=config.LANGSMITH_PROJETO)
    return _estado["tracer"]


def desativar() -> None:
    descarregar()
    _estado["tracer"] = None
    _estado["client"] = None


def obter_tracer():
    """O tracer ativo, criado na primeira chamada; None com RASTREIO_LANGSMITH desligado."""
    if not config.LANGSMITH_ATIVO:
        return None
    return _estado["tracer"] or ativar()


def anexar(cfg: dict, *, nome: str, trace_id: str, thread_id: str) -> dict:
    """Acrescenta o tracer, o nome da execução e os metadados (sem PII) ao config do invoke."""
    tracer = obter_tracer()
    if tracer is None:
        return cfg
    return {**cfg, "callbacks": [tracer], "run_name": nome, "tags": [nome],
            "metadata": {"trace_id": trace_id, "thread_id": thread_id}}


def descarregar() -> None:
    """Espera o envio dos traces pendentes. O envio roda em segundo plano e se perderia na saída da CLI."""
    if _estado["tracer"] is not None:
        _estado["tracer"].wait_for_futures()
    if _estado["client"] is not None:
        _estado["client"].flush(timeout=15)
