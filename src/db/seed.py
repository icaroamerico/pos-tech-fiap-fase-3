# O QUE: cria o banco SQLite do zero (schema.sql) e carrega os CSVs sintéticos.
# POR QUE: R4. Qualquer pessoa que clonar o repositório recria o MESMO banco com um comando.
# ABORDAGEM: sqlite3 + csv da biblioteca padrão; conexão no padrão conectar_db() da
#            Aula 06 - Criação de Agents (lá com psycopg2/Postgres; aqui SQLite, decisão 6).
# IMPACTO: data/hospital.db passa a existir para consultas.py, os grafos e os testes.
#
# Uso: python -m src.db.seed

import csv
import sqlite3
from pathlib import Path

import config

SCHEMA = Path(__file__).with_name("schema.sql")
CSV_DIR = config.RAIZ / "data" / "synthetic"
TABELAS = ["pacientes", "usuarios", "exames", "medicacoes", "alergias", "internacoes"]


def conectar_db(caminho: Path | str | None = None) -> sqlite3.Connection:
    """Mesmo papel do conectar_db() da Aula 06; row_factory devolve dicts por nome de coluna."""
    # Sem caminho, lê config.DB_PATH na hora da chamada: os testes trocam esse valor em tempo de execução.
    con = sqlite3.connect(caminho or config.DB_PATH)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    return con


def _converter(valor: str):
    if valor == "":
        return None
    try:
        return int(valor)
    except ValueError:
        try:
            return float(valor)
        except ValueError:
            return valor


def criar_banco(caminho: Path | str = config.DB_PATH, csv_dir: Path = CSV_DIR) -> dict[str, int]:
    Path(caminho).parent.mkdir(parents=True, exist_ok=True)
    con = conectar_db(caminho)
    con.executescript(SCHEMA.read_text(encoding="utf-8"))
    contagem = {}
    for tabela in TABELAS:
        with open(csv_dir / f"{tabela}.csv", encoding="utf-8") as f:
            linhas = list(csv.DictReader(f))
        colunas = list(linhas[0].keys())
        # Nomes de coluna vêm do nosso CSV; os VALORES vão sempre por parâmetro (?), nunca concatenados.
        sql = f"INSERT INTO {tabela} ({', '.join(colunas)}) VALUES ({', '.join('?' * len(colunas))})"
        con.executemany(sql, [[_converter(l[c]) for c in colunas] for l in linhas])
        contagem[tabela] = len(linhas)
    con.commit()
    con.close()
    return contagem


if __name__ == "__main__":
    print(criar_banco())
    print(f"Banco criado em {config.DB_PATH}")
