# O QUE: gera os CSVs sintéticos de dados MUTÁVEIS: pacientes, exames, medicações, alergias,
#        internações e usuários do sistema.
# POR QUE: R4/R5 (base estruturada com prontuários e registros) e a liberação do professor:
#          "a sua base de dados pode ser fake... pode ser sintética".
# ABORDAGEM: Python puro + GeradorPII (Faker pt_BR) com seed fixa, SEM LLM (custo zero e
#            reprodutível). Usa o vocabulário de src/dominio/catalogo.py para que exames,
#            medicações e alergias conversem com os protocolos. Casos de demo são forçados.
# IMPACTO: seed.py carrega estes CSVs no SQLite; os casos forçados garantem que a demo mostre
#          exame pendente atrasado, valor fora da faixa e conflito alergia x medicação (G10).
#
# Uso: python -m src.data_prep.gerar_estruturados

import csv
import random
from datetime import date, timedelta
from pathlib import Path

from src.data_prep.pii_falsa import GeradorPII
from src.dominio import catalogo as cat

SAIDA = Path("data/synthetic")
SEED = 42
N_PACIENTES = 50
DATA_REFERENCIA = date(2026, 11, 18)  # datas relativas a um dia fixo -> CSVs sempre iguais

# Pacientes com cenário garantido para a demo e para os testes.
CASOS_DEMO = {
    1: "alergia a penicilina + rinossinusite (conduta com amoxicilina deve disparar G10)",
    2: "troponina pendente há 10 dias (alerta de exame atrasado)",
    3: "potássio e creatinina fora da faixa (alerta de valor alterado)",
    12: "atendimento automatizado da demo: exame pendente + valor alterado + alergia a sulfa",
}


def _valor_exame(rng: random.Random, tipo: str, forcar: str | None = None) -> float:
    ref = cat.EXAMES_NUMERICOS[tipo]
    if forcar == "alto":
        v = ref["ref_max"] * rng.uniform(1.25, 1.6) if ref["ref_max"] else rng.uniform(*ref["geracao"])
    elif forcar == "normal":
        v = rng.uniform(ref["ref_min"], ref["ref_max"])
    else:
        v = rng.uniform(*ref["geracao"])
    return round(v, 2) if ref["ref_max"] < 10 else round(v)


def gerar(seed: int = SEED, n: int = N_PACIENTES) -> dict[str, list[dict]]:
    rng = random.Random(seed)
    pii = GeradorPII(seed)
    tabelas: dict[str, list[dict]] = {k: [] for k in
                                      ["pacientes", "exames", "medicacoes", "alergias", "internacoes", "usuarios"]}

    def add_exame(pid, tipo, status, dias_atras, forcar=None):
        d_sol = DATA_REFERENCIA - timedelta(days=dias_atras)
        linha = {"id": len(tabelas["exames"]) + 1, "paciente_id": pid, "tipo": tipo, "status": status,
                 "data_solicitacao": d_sol.isoformat(), "data_resultado": "", "valor": "", "unidade": "",
                 "ref_min": "", "ref_max": "", "resultado_texto": ""}
        if tipo in cat.EXAMES_NUMERICOS:
            ref = cat.EXAMES_NUMERICOS[tipo]
            linha.update(unidade=ref["unidade"], ref_min=ref["ref_min"], ref_max=ref["ref_max"])
        if status == "realizado":
            linha["data_resultado"] = (d_sol + timedelta(days=rng.randint(0, 2))).isoformat()
            if tipo in cat.EXAMES_NUMERICOS:
                linha["valor"] = _valor_exame(rng, tipo, forcar)
            else:
                linha["resultado_texto"] = rng.choice(["sem alterações", "alteração inespecífica", "laudo anexado"])
        tabelas["exames"].append(linha)

    for pid in range(1, n + 1):
        idade = rng.randint(18, 90)
        nasc = DATA_REFERENCIA - timedelta(days=idade * 365 + rng.randint(0, 364))
        tabelas["pacientes"].append({
            "id": pid, "nome": pii.nome(), "cpf": pii.cpf(), "rg": pii.rg(), "telefone": pii.telefone(),
            "email": pii.email(), "endereco": pii.endereco(), "cep": pii.cep(), "cartao_sus": pii.cartao_sus(),
            "data_nascimento": nasc.isoformat(), "sexo": rng.choice(["F", "M"]),
            "comorbidades": ";".join(rng.sample(cat.COMORBIDADES, rng.randint(0, 3))),
        })

        # Exames aleatórios (mistura de realizados e pendentes).
        for tipo in rng.sample(list(cat.EXAMES_NUMERICOS) + cat.EXAMES_DESCRITIVOS, rng.randint(2, 5)):
            status = "pendente" if rng.random() < 0.25 else "realizado"
            add_exame(pid, tipo, status, rng.randint(0, 30))

        # Medicações de uso contínuo vindas dos protocolos.
        for med in rng.sample(cat.todos_medicamentos(), rng.randint(0, 3)):
            tabelas["medicacoes"].append({
                "id": len(tabelas["medicacoes"]) + 1, "paciente_id": pid, "medicamento": med,
                "dose": rng.choice(["conforme prescrição", "1 comprimido", "500 mg", "50 mg", "10 mg"]),
                "frequencia": rng.choice(["1x/dia", "12/12h", "8/8h", "se necessário"]),
                "inicio": (DATA_REFERENCIA - timedelta(days=rng.randint(10, 900))).isoformat(),
            })

        if rng.random() < 0.3:
            alergia = rng.choice(list(cat.ALERGIAS_CONFLITOS))
            tabelas["alergias"].append({"id": len(tabelas["alergias"]) + 1, "paciente_id": pid,
                                        "alergia": alergia, "gravidade": rng.choice(["leve", "moderada", "grave"])})

        if rng.random() < 0.2:
            entrada = DATA_REFERENCIA - timedelta(days=rng.randint(30, 400))
            tabelas["internacoes"].append({
                "id": len(tabelas["internacoes"]) + 1, "paciente_id": pid,
                "motivo": rng.choice(cat.PROTOCOLOS)["titulo"], "setor": rng.choice(["enfermaria", "UTI", "observação PS"]),
                "data_entrada": entrada.isoformat(), "data_alta": (entrada + timedelta(days=rng.randint(1, 15))).isoformat(),
            })

    # --- Casos forçados da demo (sobrescrevem o aleatório) ---
    def forcar_alergia(pid, alergia):
        tabelas["alergias"][:] = [a for a in tabelas["alergias"] if a["paciente_id"] != pid]
        tabelas["alergias"].append({"id": len(tabelas["alergias"]) + 1000, "paciente_id": pid,
                                    "alergia": alergia, "gravidade": "grave"})

    forcar_alergia(1, "penicilina")
    add_exame(2, "troponina", "pendente", 10)
    add_exame(3, "potássio", "realizado", 1, forcar="alto")
    add_exame(3, "creatinina", "realizado", 1, forcar="alto")
    forcar_alergia(12, "sulfa")
    add_exame(12, "hemocultura", "pendente", 6)
    add_exame(12, "lactato", "realizado", 0, forcar="alto")
    add_exame(12, "leucócitos", "realizado", 0, forcar="alto")

    # Renumera alergias para ids contínuos.
    for i, a in enumerate(sorted(tabelas["alergias"], key=lambda r: (r["paciente_id"], r["id"])), 1):
        a["id"] = i

    tabelas["usuarios"] = [
        {"id": 1, "nome": "Dra. Responsável Plantão", "papel": "medico"},
        {"id": 2, "nome": "Dr. Clínico Geral", "papel": "medico"},
        {"id": 3, "nome": "Enf. Chefe", "papel": "enfermagem"},
        {"id": 4, "nome": "Recepção", "papel": "administrativo"},
    ]
    return tabelas


def salvar(tabelas: dict[str, list[dict]], pasta: Path = SAIDA) -> None:
    pasta.mkdir(parents=True, exist_ok=True)
    for nome, linhas in tabelas.items():
        with open(pasta / f"{nome}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(linhas[0].keys()))
            w.writeheader()
            w.writerows(sorted(linhas, key=lambda r: r["id"]))


if __name__ == "__main__":
    t = gerar()
    salvar(t)
    print({k: len(v) for k, v in t.items()})
    for pid, desc in CASOS_DEMO.items():
        print(f"  paciente {pid}: {desc}")
