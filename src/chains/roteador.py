# O QUE: classificador de intenção da pergunta (protocolo, paciente, conduta, fora_de_escopo) e as
#        funções de roteamento usadas nas arestas condicionais do Fluxo A.
# POR QUE: cada intenção segue um caminho diferente no grafo (RAG, prontuário, os dois, ou recusa).
#          O classificador também extrai o número do paciente citado na pergunta.
# ABORDAGEM: cadeia LCEL PROMPT_CLASSIFICADOR | LLM "roteador" | JsonOutputParser. A escolha do
#            especialista é feita pela aresta condicional do LangGraph, não por uma chain de roteamento.
#            Se o LLM falhar ou devolver JSON inválido, uma heurística por regex assume (intenção
#            "protocolo", número extraído do texto), para a pergunta nunca ficar sem rota.
# IMPACTO: src/grafos/nos_assistente.py chama classificar(); grafo_assistente.py usa rotear_*.

import json
import re

from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda

from src.chains.prompts import PROMPT_CLASSIFICADOR
from src.llm.fabrica_llm import get_llm

INTENCOES = ("protocolo", "paciente", "conduta", "fora_de_escopo")
PADRAO_PACIENTE = re.compile(r"paciente\s*(?:n[ºo°]?\.?\s*)?(\d+)", re.IGNORECASE)


def _paciente_no_texto(pergunta: str) -> int | None:
    m = PADRAO_PACIENTE.search(pergunta)
    return int(m.group(1)) if m else None


_JSON_OBJ = re.compile(r"\{.*\}", re.S)


def _objeto_json(texto: str) -> dict:
    """O modelo às vezes escreve prosa ou cerca de código antes do JSON; extrai o primeiro objeto."""
    m = _JSON_OBJ.search(texto)
    if not m:
        raise ValueError("sem objeto JSON na resposta")
    return json.loads(m.group(0))


def classificar(pergunta: str) -> dict:
    """Devolve {"intencao", "paciente_id", "origem"}; origem é "llm" ou "fallback"."""
    cadeia = PROMPT_CLASSIFICADOR | get_llm("roteador") | StrOutputParser() | RunnableLambda(_objeto_json)
    try:
        saida = cadeia.invoke({"pergunta": pergunta})
        intencao = saida.get("intencao")
        pid = saida.get("paciente_id")
        if intencao not in INTENCOES:
            raise ValueError(f"intenção desconhecida: {intencao!r}")
        pid = int(pid) if pid not in (None, "", "null") else None
        return {"intencao": intencao, "paciente_id": pid, "origem": "llm"}
    except Exception as exc:  # JSON inválido, rede fora, intenção fora da lista
        return {"intencao": "protocolo", "paciente_id": _paciente_no_texto(pergunta),
                "origem": f"fallback ({type(exc).__name__})"}


# --- Funções de roteamento (arestas condicionais do Fluxo A) ---

def rotear_entrada(state: dict) -> str:
    return "recusar" if state.get("bloqueado") else "classificar_intencao"


def rotear_intencao(state: dict) -> str:
    if state.get("bloqueado") or state.get("motivo_recusa"):
        return "recusar"
    return {"protocolo": "retrieve_documents", "paciente": "consultar_prontuario",
            "conduta": "consultar_prontuario"}.get(state.get("intencao"), "recusar")


def rotear_pos_prontuario(state: dict) -> str:
    if state.get("motivo_recusa"):
        return "recusar"
    return "retrieve_documents" if state.get("intencao") == "conduta" else "gerar_resposta"


def rotear_revisao(state: dict) -> str:
    """A revisão depende de requer_revisao (G6/G10), nunca só da intenção."""
    return "revisao_humana" if state.get("requer_revisao") else "finalizar"
