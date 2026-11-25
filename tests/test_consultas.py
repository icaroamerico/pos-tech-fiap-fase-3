# O QUE: testa o banco e as consultas do prontuário (Fase 5).
# POR QUE: aceite da Fase 5: resumo sem PII, dado novo aparece (I14), fonte presente, casos da demo.

import sys
from datetime import date, timedelta
from pathlib import Path

from src.chains.prompts import formatar_contexto_paciente
from src.data_prep.anonimizacao import tem_pii
from src.db import consultas as q

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from novo_exame import registrar_resultado  # noqa: E402


def test_resumo_sem_pii_e_com_fonte(db):
    nomes = [r["nome"] for r in db.execute("SELECT nome FROM pacientes")]
    for pid in range(1, 51):
        r = q.obter_resumo_paciente(pid, db=db)
        texto = str(r)
        assert not tem_pii(texto, nomes), f"PII no resumo do paciente {pid}"
        assert r["fonte"].startswith(f"prontuario:pacientes#{pid}")
        assert r["identificacao"] == "[PACIENTE]"


def test_paciente_inexistente(db):
    assert q.obter_resumo_paciente(999, db=db)["encontrado"] is False


def test_casos_demo(db):
    hoje = date(2026, 11, 18)
    alergias_1 = [a["alergia"] for a in q.obter_resumo_paciente(1, db=db)["alergias"]]
    assert alergias_1 == ["penicilina"]
    pend_2 = q.listar_exames_pendentes(2, db=db, hoje=hoje)["exames"]
    assert any(e["tipo"] == "troponina" and e["atrasado"] for e in pend_2)
    alt_3 = {e["tipo"] for e in q.exames_fora_da_faixa(3, db=db)["exames"]}
    assert {"potássio", "creatinina"} <= alt_3


def test_novo_exame_muda_a_resposta_sem_retreino(db):
    antes = q.listar_exames_pendentes(2, db=db)["exames"]
    assert any(e["tipo"] == "troponina" for e in antes)
    acao, eid = registrar_resultado(2, "troponina", 0.9, db=db)
    assert acao == "concluído"
    depois = q.listar_exames_pendentes(2, db=db)["exames"]
    assert not any(e["id"] == eid for e in depois)
    alterados = q.exames_fora_da_faixa(2, db=db)
    assert any(e["id"] == eid and e["direcao"] == "acima" for e in alterados["exames"])
    assert f"exames#{eid}" in alterados["fonte"] or str(eid) in alterados["fonte"]


def test_resultado_normal_novo_tira_o_exame_dos_alterados_e_guarda_o_historico(db):
    """Paciente 2 tem troponina 0,66 (acima da faixa) e outra troponina pendente."""
    antes = q.exames_fora_da_faixa(2, db=db)
    antigo = next(e for e in antes["exames"] if e["tipo"] == "troponina")
    assert antes["anteriores"] == []

    acao, eid = registrar_resultado(2, "troponina", 0.01, db=db)
    assert acao == "concluído"
    depois = q.exames_fora_da_faixa(2, db=db)
    assert not any(e["tipo"] == "troponina" for e in depois["exames"])      # o atual está normal
    historico = next(e for e in depois["anteriores"] if e["tipo"] == "troponina")
    assert historico["id"] == antigo["id"] and historico["direcao"] == "acima"
    assert historico["atual"]["valor"] == 0.01 and historico["atual"]["direcao"] is None
    assert str(antigo["id"]) in depois["fonte"]

    resumo = q.obter_resumo_paciente(2, db=db)
    pendentes = q.listar_exames_pendentes(2, db=db)["exames"]
    contexto = formatar_contexto_paciente(resumo, pendentes, depois["exames"], depois["anteriores"]).splitlines()
    linha = dict(l.split(": ", 1) for l in contexto)
    assert "troponina" not in linha["Exames alterados"]
    assert "troponina 0.66 ng/mL" in linha["Resultados anteriores fora da referência"]
    assert "(atual 0.01, dentro da referência)" in linha["Resultados anteriores fora da referência"]


def test_resultado_ainda_alterado_continua_nos_alterados(db):
    registrar_resultado(2, "troponina", 0.3, db=db)
    fora = q.exames_fora_da_faixa(2, db=db)
    atuais = [e for e in fora["exames"] if e["tipo"] == "troponina"]
    assert len(atuais) == 1 and atuais[0]["valor"] == 0.3                 # um por tipo: só o mais recente
    historico = next(e for e in fora["anteriores"] if e["tipo"] == "troponina")
    assert historico["valor"] == 0.66 and historico["atual"] == {**historico["atual"], "valor": 0.3, "direcao": "acima"}


def test_registrar_alerta_e_conduta(db):
    aid = q.registrar_alerta(12, "valor_alterado", "alta", "lactato acima da faixa", trace_id="t1", db=db)
    assert db.execute("SELECT tipo FROM alertas WHERE id = ?", (aid,)).fetchone()["tipo"] == "valor_alterado"
    cid = q.registrar_conduta(12, "t1", "sugestão", "rejeitar", None, revisor_id=1, motivo="teste", db=db)
    assert db.execute("SELECT decisao FROM condutas WHERE id = ?", (cid,)).fetchone()["decisao"] == "rejeitar"


def test_sql_parametrizado_resiste_a_injecao(db):
    r = q.obter_resumo_paciente("1 OR 1=1", db=db)
    assert r["encontrado"] is False
    assert db.execute("SELECT COUNT(*) c FROM pacientes").fetchone()["c"] == 50
