# O QUE: testa a detecção/mascaramento de PII contra dados REAIS da Faker (não strings escolhidas à mão).
# POR QUE: o relatório de anonimização ("PII depois = 0") e o guardrail G4 dependem dessas regex.
# ABORDAGEM: 500 valores de cada tipo, gerados com seed fixa; + casos de falso positivo clínico.
# IMPACTO: se a Faker ou a regex mudar, o teste quebra antes de o relatório mentir.

import pytest

from src.data_prep.anonimizacao import anonimizar, contar_pii, tem_pii
from src.data_prep.pii_falsa import GeradorPII

N = 500
TIPOS = ["CPF", "RG", "TELEFONE", "EMAIL", "CEP", "ENDERECO", "CARTAO_SUS"]


@pytest.mark.parametrize("tipo", TIPOS)
def test_regex_detecta_todos_os_valores_gerados(tipo):
    g = GeradorPII(seed=7)
    falhas = []
    for _ in range(N):
        valor = g.preencher(tipo)
        texto = f"Paciente atendido. Dado: {valor}. Retorno em 7 dias."
        if contar_pii(texto)[tipo] != 1 or tipo not in anonimizar(texto):
            falhas.append(valor)
    assert not falhas, f"{len(falhas)} valores de {tipo} não detectados, ex.: {falhas[:5]}"


def test_texto_anonimizado_fica_sem_pii():
    g = GeradorPII(seed=3)
    nome = g.nome()
    texto = (f"Paciente {nome}, CPF {g.cpf()}, RG {g.rg()}, residente na {g.endereco()}, "
             f"CEP {g.cep()}, tel. {g.telefone()}, e-mail {g.email()}, cartão SUS {g.cartao_sus()}.")
    assert sum(contar_pii(texto, [nome]).values()) == 8
    limpo = anonimizar(texto, [nome])
    assert not tem_pii(limpo, [nome]), limpo
    assert "[PACIENTE]" in limpo


def test_nome_curto_primeiro_e_ultimo():
    assert anonimizar("Sra. Ana Souza retornou.", ["Ana Lima Souza"]) == "Sra. [PACIENTE] retornou."


@pytest.mark.parametrize("texto", [
    "Amoxicilina 500 mg de 8/8h por 7 dias.",
    "Hemoglobina 13,5 g/dL; plaquetas 150000/mm³; creatinina 1.2 mg/dL.",
    "Consulta em 12/03/2026 às 14:30, PA 130/80 mmHg.",
    "Glicemia 99 mg/dL. Protocolo PROT-CARD-001 versão 2.",
    "Leucócitos 11000/mm³, troponina 0.04 ng/mL.",
])
def test_sem_falso_positivo_em_texto_clinico(texto):
    assert contar_pii(texto) == {}, contar_pii(texto)
    assert anonimizar(texto) == texto
