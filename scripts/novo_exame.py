# O QUE: registra um resultado de exame com data de HOJE (ou conclui um exame pendente).
# POR QUE: I14 / exemplo do professor: "fiz um exame ontem, tá pronto... tem que ter essa
#          dinâmica". Mostra que o dado MUTÁVEL chega à resposta sem retreinar o modelo.
# ABORDAGEM: UPDATE/INSERT parametrizado no SQLite (padrão Aula 06).
# IMPACTO: na demo, a mesma pergunta antes e depois deste script muda de resposta.
#
# Uso: python scripts/novo_exame.py <paciente_id> <tipo> <valor>
#      ex.: python scripts/novo_exame.py 2 troponina 0.9

import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.db.seed import conectar_db  # noqa: E402
from src.dominio.catalogo import EXAMES_NUMERICOS  # noqa: E402


def registrar_resultado(paciente_id: int, tipo: str, valor: float, db=None) -> tuple[str, int]:
    con = db or conectar_db()
    hoje = date.today().isoformat()
    ref = EXAMES_NUMERICOS.get(tipo, {})
    pendente = con.execute("SELECT id FROM exames WHERE paciente_id = ? AND tipo = ? AND status = 'pendente' "
                           "ORDER BY data_solicitacao LIMIT 1", (paciente_id, tipo)).fetchone()
    if pendente:
        con.execute("UPDATE exames SET status = 'realizado', data_resultado = ?, valor = ?, unidade = ?, "
                    "ref_min = ?, ref_max = ? WHERE id = ?",
                    (hoje, valor, ref.get("unidade"), ref.get("ref_min"), ref.get("ref_max"), pendente["id"]))
        acao, exame_id = "concluído", pendente["id"]
    else:
        cur = con.execute("INSERT INTO exames (paciente_id, tipo, status, data_solicitacao, data_resultado, valor, "
                          "unidade, ref_min, ref_max) VALUES (?, ?, 'realizado', ?, ?, ?, ?, ?, ?)",
                          (paciente_id, tipo, hoje, hoje, valor, ref.get("unidade"), ref.get("ref_min"), ref.get("ref_max")))
        acao, exame_id = "inserido", cur.lastrowid
    con.commit()
    return acao, exame_id


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit("Uso: python scripts/novo_exame.py <paciente_id> <tipo> <valor>")
    acao, eid = registrar_resultado(int(sys.argv[1]), sys.argv[2], float(sys.argv[3]))
    print(f"Exame {eid} {acao}: paciente {sys.argv[1]}, {sys.argv[2]} = {sys.argv[3]} ({date.today()})")
