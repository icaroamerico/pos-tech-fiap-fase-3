# O QUE: configuração central do projeto: lê o .env, expõe as flags e valida o ambiente.
# POR QUE: R9 (projeto modularizado) e base de tudo que chama LLM, banco, RAG e log.
# ABORDAGEM: load_dotenv() + validate_environment(), que falha cedo com mensagem clara se faltar a
#            chave do Claude ou se o Ollama (no Mac ou no EC2 por túnel SSH) não responder.
# IMPACTO: os demais módulos importam daqui (nada de os.getenv espalhado); trocar
#          modelo base -> fine-tuned é só mudar USE_FINETUNED no .env.

import os
from pathlib import Path

import requests
from dotenv import dotenv_values, load_dotenv

RAIZ = Path(__file__).resolve().parent
_ARQUIVO_ENV = dotenv_values(RAIZ / ".env")
load_dotenv(RAIZ / ".env")
# O shell pode exportar ANTHROPIC_API_KEY/ANTHROPIC_BASE_URL de outra ferramenta (ex.: um proxy local que
# limita a saída). O load_dotenv não sobrescreve o que já existe, então a chave do .env é aplicada aqui e o
# endpoint do Claude é passado explicitamente ao cliente (ANTHROPIC_BASE_URL abaixo).
if _ARQUIVO_ENV.get("ANTHROPIC_API_KEY"):
    os.environ["ANTHROPIC_API_KEY"] = _ARQUIVO_ENV["ANTHROPIC_API_KEY"]


def _bool(nome: str, padrao: str = "false") -> bool:
    return os.getenv(nome, padrao).strip().lower() in {"1", "true", "sim", "yes"}


# --- LLM de resposta servido pelo Ollama (no Mac ou no EC2 por túnel SSH) ---
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11435")
LLM_BASE_MODEL = os.getenv("LLM_BASE_MODEL", "llama3.2:3b")
LLM_FINETUNED_MODEL = os.getenv("LLM_FINETUNED_MODEL", "assistente-medico-ft")
USE_FINETUNED = _bool("USE_FINETUNED")
# Opções de geração do modelo de resposta, as mesmas no app (fabrica_llm), na comparação A/B (avaliar_modelo)
# e nos PARAMETER do models/Modelfile. Sem penalidade de repetição, o fine-tuned repetiu a mesma expressão até
# o limite de tokens em 22 de 67 respostas do teste; com repeat_penalty 1.15 e repeat_last_n 128, nenhuma das
# 22 repetiu (_historico/relatorios/v2-sem-penalidade/diagnostico_repeticao.json). num_predict limita a resposta que ainda entrar
# em loop; sem ele, o Ollama só para no fim da janela de contexto.
OLLAMA_OPCOES = {"temperature": 0.2, "num_predict": 1024, "repeat_penalty": 1.15, "repeat_last_n": 128}

# --- LLM de apoio: Claude (roteador, filtro de relevância, alertas e geração de dados) ---
# Regra: não passar temperature/top_p/top_k aos modelos Claude atuais (retornam erro 400).
CLAUDE_MODELO_RAPIDO = os.getenv("CLAUDE_MODELO_RAPIDO", "claude-haiku-5-5")
CLAUDE_MODELO_GERACAO = os.getenv("CLAUDE_MODELO_GERACAO", "claude-sonnet-5-5")
# Só o valor do .env conta; uma variável herdada do shell nunca redireciona as chamadas do projeto.
ANTHROPIC_BASE_URL = _ARQUIVO_ENV.get("ANTHROPIC_BASE_URL") or "https://api.anthropic.com"

# --- Embeddings do RAG (modelo local, sem custo por consulta) ---
EMBEDDINGS_PROVIDER = os.getenv("EMBEDDINGS_PROVIDER", "huggingface")
EMBEDDINGS_MODEL = os.getenv("EMBEDDINGS_MODEL", "intfloat/multilingual-e5-small")

# --- Caminhos ---
DB_PATH = RAIZ / os.getenv("DB_PATH", "data/hospital.db")
VECTORSTORE_PATH = RAIZ / os.getenv("VECTORSTORE_PATH", "vectorstore")
AUDIT_LOG_PATH = RAIZ / os.getenv("AUDIT_LOG_PATH", "analise/logs/audit.jsonl")
RELATORIOS_PATH = RAIZ / "analise" / "relatorios"

# --- Modo do LLM: "real" chama Ollama/Claude; "fake" usa respostas roteirizadas (sem custo) ---
LLM_MODO = os.getenv("LLM_MODO", "real").strip().lower()

# --- Rastreio no LangSmith (opcional, desligado por padrão; ver src/observabilidade/langsmith_rastreio.py) ---
# Liga com RASTREIO_LANGSMITH=true e LANGSMITH_API_KEY no .env. As variáveis padrão do LangChain ligariam um
# tracer sem anonimização em toda chamada de LLM, inclusive fora dos grafos; por isso o projeto se recusa a
# iniciar com qualquer uma delas ligada.
LANGSMITH_ATIVO = _bool("RASTREIO_LANGSMITH")
LANGSMITH_PROJETO = os.getenv("LANGSMITH_PROJECT", "assistente-medico")
_TRACING_SEM_ANONIMIZACAO = [v for v in ("LANGSMITH_TRACING", "LANGSMITH_TRACING_V2", "LANGCHAIN_TRACING",
                                         "LANGCHAIN_TRACING_V2") if _bool(v)]
if _TRACING_SEM_ANONIMIZACAO:
    raise EnvironmentError(
        f"{_TRACING_SEM_ANONIMIZACAO} ligada(s): enviaria prompts com dados de paciente ao LangSmith sem "
        "anonimização. Remova do .env/shell e use RASTREIO_LANGSMITH=true."
    )


def modelo_resposta() -> str:
    """Tag do modelo que gera a resposta clínica: sempre o fine-tuned quando ativo."""
    return LLM_FINETUNED_MODEL if USE_FINETUNED else LLM_BASE_MODEL


def validate_environment(checar_ollama: bool = True) -> None:
    """Falha cedo, com mensagem clara, se faltar chave ou se o Ollama não responder."""
    required_vars = ["ANTHROPIC_API_KEY"]
    missing = [var for var in required_vars if not os.getenv(var)]
    if missing:
        raise EnvironmentError(f"Variáveis de ambiente ausentes no .env: {missing}")

    if not checar_ollama:
        return
    try:
        resp = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5)
        resp.raise_for_status()
    except requests.RequestException as exc:
        raise EnvironmentError(
            f"Ollama inacessível em {OLLAMA_BASE_URL} ({exc.__class__.__name__}). "
            "EC2 desligado ou túnel fechado; rode `scripts/ec2.sh start` e `scripts/ec2.sh tunnel`."
        ) from exc

    modelos = {m["name"] for m in resp.json().get("models", [])}
    modelos |= {n.removesuffix(":latest") for n in modelos}  # Ollama lista "tag:latest" para tags sem versão
    if modelo_resposta() not in modelos:
        raise EnvironmentError(
            f"Modelo '{modelo_resposta()}' não encontrado no Ollama do EC2. Disponíveis: {sorted(modelos)}"
        )


if __name__ == "__main__":
    validate_environment()
    print(f"Ambiente OK | Ollama: {OLLAMA_BASE_URL} | modelo de resposta: {modelo_resposta()}")
