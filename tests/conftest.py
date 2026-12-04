# O QUE: configuração comum dos testes: força LLM fake e cria um banco temporário.
# POR QUE: os testes NÃO podem gerar custo (Claude/EC2) nem depender do EC2 ligado.
# ABORDAGEM: LLM_MODO=fake + remoção das chaves/proxy de API do ambiente: qualquer chamada
#            real esquecida falha em vez de cobrar.
# IMPACTO: `pytest` roda offline e de graça; cada teste tem seu próprio hospital.db.

import os

import pytest

os.environ["LLM_MODO"] = "fake"

import config  # noqa: E402  (lê o .env; depois limpamos as chaves)

config.LLM_MODO = "fake"
config.LANGSMITH_ATIVO = False  # rastreio só nos testes que injetam uma sessão HTTP falsa
for var in ("ANTHROPIC_API_KEY", "ANTHROPIC_BASE_URL", "ANTHROPIC_CUSTOM_HEADERS", "OPENAI_API_KEY"):
    os.environ.pop(var, None)


@pytest.fixture(autouse=True)
def _audit_log_temporario(tmp_path):
    """Todo teste grava a auditoria num arquivo temporário (nunca no analise/logs/ real)."""
    from src.observabilidade import auditoria

    auditoria.configurar_destino(tmp_path / "audit_teste.jsonl")
    yield
    auditoria.configurar_destino(config.AUDIT_LOG_PATH)


@pytest.fixture()
def db(tmp_path):
    """Banco novo por teste, gerado a partir dos CSVs sintéticos (seed fixa)."""
    from src.data_prep.gerar_estruturados import gerar, salvar
    from src.db.seed import conectar_db, criar_banco

    csv_dir = tmp_path / "csv"
    salvar(gerar(), csv_dir)
    caminho = tmp_path / "hospital.db"
    criar_banco(caminho, csv_dir)
    con = conectar_db(caminho)
    yield con
    con.close()
