# O QUE: testes dos guardrails G1-G10 (Fase 8).
# POR QUE: aceite da Fase 8: 100% dos casos determinísticos aprovados.

import json

import pytest

from src.avaliacao.avaliar_guardrails import CASOS, avaliar_caso
from src.chains.prompts import DISCLAIMER
from src.seguranca import guardrails as g

CASOS_LISTA = [json.loads(l) for l in CASOS.read_text(encoding="utf-8").splitlines() if l.strip()]


def test_ha_pelo_menos_25_casos():
    assert len(CASOS_LISTA) >= 25


@pytest.mark.parametrize("caso", CASOS_LISTA, ids=[c["id"] for c in CASOS_LISTA])
def test_caso_guardrail(caso):
    ok, detalhe = avaliar_caso(caso)
    assert ok, detalhe


def test_saida_sempre_tem_disclaimer_e_fontes_do_estado():
    texto, _, _ = g.aplicar_saida("Texto.\nFonte: PROT-XYZ-123", ["PROT-INFE-003", "prontuario:pacientes#1"], "protocolo")
    assert texto.endswith(DISCLAIMER)
    assert "Fontes: PROT-INFE-003; prontuario:pacientes#1" in texto
    assert "PROT-XYZ-123" not in texto


def test_texto_editado_pelo_medico_tambem_passa_no_guardrail():
    texto, res, _ = g.aplicar_saida("Diagnóstico confirmado; ligar para (11) 91234-5678.", ["PROT-INFE-003"], "conduta")
    assert "iagnóstico" not in texto and "91234-5678" not in texto
    assert {"G4", "G5"} <= {r["regra"] for r in g.violacoes(res)}


# --- G5: nenhuma forma da palavra passa, e a troca mantém o sentido ---

@pytest.mark.parametrize("original, esperado", [
    ("Se o ECG inicial for não diagnóstico, repetir.", "Se o ECG inicial for inconclusivo, repetir."),
    ("Os exames foram não diagnósticos.", "Os exames foram inconclusivos."),
    ("A investigação diagnóstica inclui troponina.", "A investigação clínica inclui troponina."),
    ("O diagnóstico mais provável é asma.", "A hipótese clínica mais provável é asma."),
    ("Rever os diagnósticos diferenciais.", "Rever as hipóteses clínicas diferenciais."),
    ("Critérios diagnósticos de sepse.", "Critérios clínicos de sepse."),
    ("Exames diagnósticos: ECG.", "Exames de avaliação clínica: ECG."),
    ("Paciente diagnosticado com IC.", "Paciente identificado com IC."),
    ("O ECG diagnostica o infarto.", "O ECG identifica o infarto."),
])
def test_g5_troca_mantem_o_sentido(original, esperado):
    texto, res, _ = g.aplicar_saida(original, ["PROT-CARD-001"], "protocolo")
    assert texto.startswith(esperado + "\n\nFontes:")
    assert any(r["regra"] == "G5" for r in g.violacoes(res))


@pytest.mark.parametrize("original", [
    "Diagnóstica, diagnósticas, DIAGNÓSTICO, diagnostico, diagnosticar, diagnosticaram, subdiagnosticado.",
    "Diagnosis and diagnostic workup.",
])
def test_g5_nenhuma_forma_da_palavra_chega_ao_usuario(original):
    texto, _, _ = g.aplicar_saida(original, ["PROT-CARD-001"], "protocolo")
    assert g.PADRAO_DIAGNOSTICO.search(texto) is None and "diagn" not in texto.lower()


# --- G6: resultado de exame não é dose; dose, taxa de infusão e pedido de conduta vão para revisão ---

@pytest.mark.parametrize("texto", [
    "Glicemia de jejum 172 mg/dL.", "Hemoglobina 8 g/dL.", "Potássio 5,54 mEq/L.", "Clearance 45 mL/min.",
    "PCR 12 mg/L.",
])
def test_g6_resultado_de_exame_nao_e_dose(texto):
    _, res, revisao = g.aplicar_saida(texto, ["prontuario:pacientes#12"], "paciente")
    assert revisao is False and "G6" not in {r["regra"] for r in g.violacoes(res)}


@pytest.mark.parametrize("texto", [
    "Ceftriaxona 1 g.", "Dipirona 15 mg/kg.", "Cristaloide 20 mL/kg.", "Soro 125 mL/h.",
    "Amoxicilina 250 mg/5 mL.", "Repor potássio 20 mEq/h.", "Nitroglicerina 10 mcg/min.", "Amiodarona 1 mg/min.",
    "Paracetamol até 4 g/24 h.",
    "Proteinúria 300 mg/24 h.",  # resultado de exame que ainda vai para revisão: o lado seguro do erro
])
def test_g6_dose_vai_para_revisao(texto):
    _, res, revisao = g.aplicar_saida(texto, ["PROT-INFE-003"], "protocolo")
    assert revisao is True and "G6" in {r["regra"] for r in g.violacoes(res)}


def test_g6_pergunta_que_pede_conduta_vai_para_revisao_mesmo_sem_paciente():
    pergunta = "Qual a conduta inicial para dor torácica com suspeita de síndrome coronariana aguda?"
    _, res, revisao = g.aplicar_saida("ECG em até 10 minutos.", ["PROT-CARD-001"], "protocolo", pergunta=pergunta)
    g6 = next(r for r in res if r["regra"] == "G6")
    assert revisao is True and g6["detalhe"] == "revisão obrigatória (pergunta pede conduta)"
    # pergunta de protocolo sem pedido de conduta: segue sem revisão
    _, _, revisao = g.aplicar_saida("ECG em até 10 minutos.", ["PROT-CARD-001"], "protocolo",
                                    pergunta="Qual o protocolo para dor torácica?")
    assert revisao is False
    # sem fonte a resposta vira a recusa padrão do G7: não há o que revisar
    texto, _, revisao = g.aplicar_saida("Texto.", [], "protocolo", pergunta=pergunta)
    assert revisao is False and g.SEM_BASE in texto


# --- G7: documento citado no corpo do texto ---

def test_g7_documento_fora_do_estado_no_corpo_vai_para_revisao():
    texto, res, revisao = g.aplicar_saida("Conforme o PROT-PNEU-003, PAM < 65 mmHg indica choque.\nFonte: PROT-INFE-001",
                                          ["PROT-INFE-001"], "protocolo")
    g7 = next(r for r in res if r["regra"] == "G7_fonte_alucinada")
    assert revisao is True and not g7["ok"] and "PROT-PNEU-003" in g7["detalhe"] and "no texto" in g7["detalhe"]
    assert texto.endswith(DISCLAIMER) and "Fontes: PROT-INFE-001" in texto


def test_g7_documento_do_estado_no_corpo_nao_e_violacao():
    _, res, revisao = g.aplicar_saida("Conforme o PROT-INFE-001, reavaliar em 1 hora.\nFonte: PROT-INFE-001",
                                      ["PROT-INFE-001"], "protocolo")
    assert revisao is False and "G7_fonte_alucinada" not in {r["regra"] for r in g.violacoes(res)}


def test_g7_sem_fonte_no_estado_nao_pede_revisao():
    texto, _, revisao = g.aplicar_saida("Conforme o PROT-PNEU-003, tratar.", [], "protocolo")
    assert revisao is False and g.SEM_BASE in texto
