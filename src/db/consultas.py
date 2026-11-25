# O QUE: consultas ao prontuário: resumo SEM PII, exames pendentes, exames fora da faixa,
#        alergias, registro de alertas e de condutas. Cada retorno traz a FONTE estruturada.
# POR QUE: R4 (consultar prontuários), R5 (contextualizar com dado ATUAL do paciente) e
#          explainability (indicar a fonte: "prontuario:pacientes#12; exames#45").
# ABORDAGEM: padrão da Aula 06 - Criação de Agents: função Python com SQL PARAMETRIZADO cujo
#            resultado é enviado ao LLM. Também expostas como @tool (padrão LangGraph Aula 04).
# IMPACTO: Fluxo A injeta obter_resumo_paciente() no prompt; Fluxo B usa as @tool nos agentes.
#          PII (nome, CPF, telefone...) nunca sai deste módulo (aceite da Fase 5 e guardrail G4).

from datetime import date, datetime

from langchain_core.tools import tool

from src.db.seed import conectar_db

DIAS_EXAME_ATRASADO = 5


def _idade(nascimento: str, hoje: date | None = None) -> int:
    hoje = hoje or date.today()
    n = date.fromisoformat(nascimento)
    return hoje.year - n.year - ((hoje.month, hoje.day) < (n.month, n.day))


def _fonte(tabela: str, ids: list[int]) -> str:
    return f"{tabela}#{','.join(map(str, ids))}" if ids else ""


def obter_resumo_paciente(paciente_id: int, db=None) -> dict:
    """Resumo clínico SEM PII. O nome vira [PACIENTE]; CPF, telefone e endereço não são lidos."""
    con = db or conectar_db()
    p = con.execute("SELECT id, data_nascimento, sexo, comorbidades FROM pacientes WHERE id = ?",
                    (paciente_id,)).fetchone()
    if p is None:
        return {"encontrado": False, "paciente_id": paciente_id, "fonte": ""}
    alergias = con.execute("SELECT id, alergia, gravidade FROM alergias WHERE paciente_id = ?", (paciente_id,)).fetchall()
    meds = con.execute("SELECT id, medicamento, dose, frequencia FROM medicacoes WHERE paciente_id = ?", (paciente_id,)).fetchall()
    exames = con.execute(
        "SELECT id, tipo, status, data_resultado, valor, unidade, ref_min, ref_max, resultado_texto "
        "FROM exames WHERE paciente_id = ? ORDER BY data_solicitacao DESC", (paciente_id,)).fetchall()
    fontes = [f"pacientes#{p['id']}", _fonte("alergias", [a["id"] for a in alergias]),
              _fonte("medicacoes", [m["id"] for m in meds]), _fonte("exames", [e["id"] for e in exames])]
    return {
        "encontrado": True,
        "paciente_id": p["id"],
        "identificacao": "[PACIENTE]",
        "idade": _idade(p["data_nascimento"]),
        "sexo": p["sexo"],
        "comorbidades": [c for c in (p["comorbidades"] or "").split(";") if c],
        "alergias": [dict(a) for a in alergias],
        "medicacoes": [dict(m) for m in meds],
        "exames": [dict(e) for e in exames],
        "fonte": "prontuario:" + "; ".join(f for f in fontes if f),
    }


def listar_exames_pendentes(paciente_id: int, db=None, hoje: date | None = None) -> dict:
    con = db or conectar_db()
    hoje = hoje or date.today()
    linhas = con.execute("SELECT id, tipo, data_solicitacao FROM exames WHERE paciente_id = ? AND status = 'pendente'",
                         (paciente_id,)).fetchall()
    itens = []
    for e in linhas:
        dias = (hoje - date.fromisoformat(e["data_solicitacao"])).days
        itens.append({**dict(e), "dias_pendente": dias, "atrasado": dias > DIAS_EXAME_ATRASADO})
    return {"exames": itens, "fonte": "prontuario:" + _fonte("exames", [e["id"] for e in linhas]) if linhas else ""}


def _direcao(exame: dict) -> str | None:
    """'acima' ou 'abaixo' da faixa de referência; None quando está dentro ou a faixa não foi informada."""
    if exame["ref_min"] is not None and exame["valor"] < exame["ref_min"]:
        return "abaixo"
    if exame["ref_max"] is not None and exame["valor"] > exame["ref_max"]:
        return "acima"
    return None


def exames_fora_da_faixa(paciente_id: int, db=None) -> dict:
    """Resultados fora da faixa de referência, com o resultado atual separado dos anteriores.

    "exames": só o resultado mais recente de cada tipo de exame, quando ele está fora da faixa. É o que
    vale para alertas e conduta: uma troponina que voltou ao normal não gera alerta de novo.
    "anteriores": resultados antigos fora da faixa, cada um com o resultado atual do mesmo tipo em
    "atual", para o modelo ver a evolução. O banco guarda todos os resultados; nada é apagado.
    """
    con = db or conectar_db()
    linhas = con.execute(
        "SELECT id, tipo, valor, unidade, ref_min, ref_max, data_resultado FROM exames "
        "WHERE paciente_id = ? AND status = 'realizado' AND valor IS NOT NULL "
        "ORDER BY data_resultado DESC, id DESC", (paciente_id,)).fetchall()
    atual_por_tipo, atuais, anteriores = {}, [], []
    for exame in map(dict, linhas):
        direcao = _direcao(exame)
        atual = atual_por_tipo.setdefault(exame["tipo"], exame)
        if direcao is None:
            continue
        if atual is exame:
            atuais.append({**exame, "direcao": direcao})
        else:
            anteriores.append({**exame, "direcao": direcao, "atual": {
                "valor": atual["valor"], "data_resultado": atual["data_resultado"], "direcao": _direcao(atual)}})
    atuais.sort(key=lambda e: e["id"])
    anteriores.sort(key=lambda e: e["id"])
    ids = sorted(e["id"] for e in atuais + anteriores)
    return {"exames": atuais, "anteriores": anteriores, "fonte": "prontuario:" + _fonte("exames", ids) if ids else ""}


def registrar_alerta(paciente_id: int, tipo: str, severidade: str, mensagem: str,
                     trace_id: str | None = None, db=None) -> int:
    con = db or conectar_db()
    cur = con.execute(
        "INSERT INTO alertas (paciente_id, tipo, severidade, mensagem, criado_em, trace_id) VALUES (?, ?, ?, ?, ?, ?)",
        (paciente_id, tipo, severidade, mensagem, datetime.now().isoformat(timespec="seconds"), trace_id))
    con.commit()
    return cur.lastrowid


def registrar_conduta(paciente_id: int | None, trace_id: str, sugestao: str, decisao: str,
                      texto_final: str | None, revisor_id: int, motivo: str | None = None, db=None) -> int:
    con = db or conectar_db()
    cur = con.execute(
        "INSERT INTO condutas (paciente_id, trace_id, sugestao, decisao, texto_final, revisor_id, motivo, criado_em) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (paciente_id, trace_id, sugestao, decisao, texto_final, revisor_id, motivo,
         datetime.now().isoformat(timespec="seconds")))
    con.commit()
    return cur.lastrowid


def obter_usuario(usuario_id: int, db=None) -> dict | None:
    con = db or conectar_db()
    u = con.execute("SELECT id, nome, papel FROM usuarios WHERE id = ?", (usuario_id,)).fetchone()
    return dict(u) if u else None


# --- Versões @tool para os agentes ReAct do Fluxo B (padrão LangGraph Aula 04) ---

@tool
def tool_resumo_paciente(paciente_id: int) -> dict:
    """Resumo clínico do paciente (sem dados pessoais): idade, sexo, comorbidades, alergias, medicações e exames."""
    return obter_resumo_paciente(paciente_id)


@tool
def tool_exames_pendentes(paciente_id: int) -> dict:
    """Exames pendentes do paciente, com dias de espera e se estão atrasados."""
    return listar_exames_pendentes(paciente_id)


@tool
def tool_exames_alterados(paciente_id: int) -> dict:
    """Exames cujo resultado mais recente está fora da faixa de referência ("exames") e resultados
    anteriores que estiveram fora da faixa, com o valor atual de cada um ("anteriores")."""
    return exames_fora_da_faixa(paciente_id)
