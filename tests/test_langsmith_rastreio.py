# O QUE: testa o rastreio no LangSmith: desligado não muda nada; ligado, o que sairia pela rede não
#        contém nenhum dado pessoal do banco e a árvore traz os nós e as chamadas de LLM.
# POR QUE: a anonimização só vale se for conferida no conteúdo que de fato seria enviado, depois de
#          todo o caminho do LangChain (serialização das mensagens, batch, compressão).
# ABORDAGEM: Client do langsmith com uma sessão HTTP falsa que grava os corpos das requisições e
#            responde 200; LLM fake; grafos reais. Nenhuma requisição sai da máquina.
# IMPACTO: se uma regex ou a lista de nomes deixar escapar algum campo, o teste aponta qual.

import re

import pytest
import requests

import config
from src.grafos import grafo_assistente as A
from src.grafos import grafo_atendimento as B
from src.grafos.execucao import config_thread
from src.observabilidade import langsmith_rastreio as R
from tests.test_grafos import banco, indice  # noqa: F401  (fixtures reaproveitadas)

CAMPOS_PII = ("nome", "cpf", "rg", "telefone", "email", "endereco", "cep", "cartao_sus")


class SessaoFalsa(requests.Session):
    def __init__(self):
        super().__init__()
        self.corpos: list[bytes] = []

    def request(self, method, url, *args, **kwargs):
        dados = kwargs.get("data")
        if isinstance(dados, str):
            dados = dados.encode()
        elif dados is not None and not isinstance(dados, (bytes, bytearray)):
            dados = dados.to_string()
        self.corpos.append(bytes(dados or b""))
        resp = requests.Response()
        resp.status_code, resp._content, resp.url = 200, b"{}", url
        resp.headers["Content-Type"] = "application/json"
        return resp


@pytest.fixture()
def sessao(banco, monkeypatch):  # noqa: F811
    monkeypatch.setenv("LANGSMITH_API_KEY", "chave-de-teste")
    monkeypatch.setenv("LANGSMITH_ENDPOINT", "http://langsmith.teste.invalid")
    monkeypatch.setattr(config, "LANGSMITH_ATIVO", True)
    s = SessaoFalsa()
    R.ativar(session=s)
    yield s
    R.desativar()


def _linha(sql: str, *params) -> dict:
    from src.db.seed import conectar_db

    con = conectar_db()
    try:
        return dict(con.execute(sql, params).fetchone())
    finally:
        con.close()


def _vazamentos(corpo: bytes, paciente: dict, usuario: dict) -> list[str]:
    valores = {c: str(paciente[c]) for c in CAMPOS_PII if paciente.get(c)}
    valores["primeiro_nome"] = paciente["nome"].split()[0]
    valores["usuario"] = usuario["nome"]
    texto = corpo.decode("utf-8", errors="replace")
    return [c for c, v in valores.items() if re.search(rf"(?<!\w){re.escape(v)}(?!\w)", texto, re.IGNORECASE)]


def test_desligado_nao_anexa_tracer(monkeypatch):
    monkeypatch.setattr(config, "LANGSMITH_ATIVO", False)
    cfg = config_thread("t")
    assert R.anexar(cfg, nome="x", trace_id="tr", thread_id="t") is cfg


def test_mascarar_nomes_com_borda_de_palavra():
    padroes = R.compilar_nomes(["Ana Lima Souza"], ["Dra. Beatriz Ramos"])
    texto = R.mascarar("Ana Souza (Ana) fez anamnese com Dra. Beatriz Ramos; CPF 123.456.789-09", padroes)
    assert texto == "[PACIENTE] ([PACIENTE]) fez anamnese com [USUARIO]; CPF [CPF]"


def test_fluxo_a_envia_arvore_sem_pii(sessao):
    paciente = _linha("SELECT * FROM pacientes WHERE id = 2")
    usuario = _linha("SELECT id, nome, papel FROM usuarios WHERE id = 1")
    pergunta = (f"Quais exames pendentes do paciente 2? É o {paciente['nome']}, CPF {paciente['cpf']}, "
                f"telefone {paciente['telefone']}, e-mail {paciente['email']}. Pode chamar de "
                f"{paciente['nome'].split()[0]}.")
    app = A.criar_grafo_assistente()
    A.perguntar(app, pergunta, usuario=usuario, thread_id=A.novo_thread(usuario["id"]))

    corpo = b"".join(sessao.corpos)
    assert corpo, "nenhum trace enviado"
    assert _vazamentos(corpo, paciente, usuario) == []
    assert b"[PACIENTE]" in corpo and b"[CPF]" in corpo
    nomes = set(re.findall(rb'"name":"([^"]+)"', corpo))
    assert b"fluxo_a_assistente" in nomes and b"classificar_intencao" in nomes
    assert b'"run_type":"llm"' in corpo  # chamadas de LLM aninhadas nos nós


def test_fluxo_b_pausa_e_retomada_sem_pii(sessao):
    paciente = _linha("SELECT * FROM pacientes WHERE id = 12")
    medico = _linha("SELECT id, nome, papel FROM usuarios WHERE id = 1")
    app = B.criar_grafo_atendimento()
    r = B.iniciar_atendimento(app, 12, usuario=medico)
    assert r["pausado"]
    B.decidir(app, thread_id=r["thread_id"], acao="aprovar", revisor_id=medico["id"])

    corpo = b"".join(sessao.corpos)
    assert _vazamentos(corpo, paciente, medico) == []
    assert corpo.count(r["trace_id"].encode()) >= 2  # pausa e retomada ligadas pelo trace_id
    assert b"fluxo_b_atendimento" in corpo
