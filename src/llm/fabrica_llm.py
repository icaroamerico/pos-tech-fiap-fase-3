# O QUE: fábrica única de LLMs por PAPEL: "resposta" (modelo do hospital no Ollama do EC2),
#        "roteador"/"filtro"/"alerta" (Claude Haiku) e "geracao" (Claude Haiku, dados sintéticos).
#        Com LLM_MODO=fake devolve um modelo roteirizado, sem rede e sem custo.
# POR QUE: R3 (pipeline que integra a LLM customizada) e o requisito de que a resposta clínica
#          venha SEMPRE do modelo fine-tuned quando ativo (USE_FINETUNED).
# ABORDAGEM: trocar de provedor no LangChain é trocar a classe do chat model (Aula 05 -
#            Integração com LLM); aula usa langchain_community.llms.Ollama -> equivalente atual
#            langchain_ollama.ChatOllama (servido no EC2 via base_url). Claude via
#            langchain_anthropic, SEM temperature/top_p/top_k (os modelos atuais rejeitam).
# IMPACTO: todo nó chama get_llm(papel); o callback de auditoria vai anexado em todos.

import json
import re
from typing import Any, Callable

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

import config
from src.observabilidade.callbacks import HANDLER

PAPEIS_CLAUDE = {"roteador": config.CLAUDE_MODELO_RAPIDO, "filtro": config.CLAUDE_MODELO_RAPIDO,
                 "reescrita": config.CLAUDE_MODELO_RAPIDO,
                 "alerta": config.CLAUDE_MODELO_RAPIDO, "geracao": config.CLAUDE_MODELO_RAPIDO}  # Sonnet 5.5 esgota 2048 tokens em raciocínio; Haiku 5.5 gera o JSON

_STOP = {"qual", "quais", "para", "como", "sobre", "paciente", "protocolo", "deve", "fazer", "conduta",
         "trecho", "pergunta", "esse", "essa", "este", "esta", "com", "sem", "uma", "dos", "das", "nos", "nas"}


def _palavras(texto: str) -> set[str]:
    return {w for w in re.findall(r"[a-zà-ú]{4,}", texto.lower()) if w not in _STOP}


# --- Respostas roteirizadas do modo fake (determinísticas; só para testes e demo offline) ---

def _fake_roteador(prompt: str) -> str:
    pergunta = prompt.rsplit("Pergunta:", 1)[-1].lower()
    m = re.search(r"paciente\s*(?:n[ºo°]?\.?\s*)?(\d+)", pergunta)
    pid = int(m.group(1)) if m else None
    # "dele"/"desse paciente": pergunta de continuação; o grafo usa o paciente em foco da conversa.
    continuacao = re.search(r"\b(?:dele|dela|desse paciente|deste paciente|mesmo paciente)\b", pergunta)
    from src.seguranca.guardrails import pede_conduta  # mesma lista de palavras da regra G6 sobre a pergunta
    if pede_conduta(pergunta) and (pid or continuacao):
        intencao = "conduta"
    elif pid or continuacao:
        intencao = "paciente"
    elif any(w in pergunta for w in ("futebol", "receita de bolo", "capital", "filme", "piada")):
        intencao = "fora_de_escopo"
    else:
        intencao = "protocolo"
    return json.dumps({"intencao": intencao, "paciente_id": pid})


def _fake_filtro(prompt: str) -> str:
    pergunta = prompt.split("Pergunta:", 1)[1].split("Trechos:", 1)[0]
    trechos = re.split(r"\[Trecho (\d+)\]", prompt.split("Trechos:", 1)[1])
    alvo = _palavras(pergunta)
    saida = []
    for i in range(1, len(trechos), 2):
        sobreposicao = len(alvo & _palavras(trechos[i + 1]))
        saida.append({"trecho": int(trechos[i]), "relevante": sobreposicao > 0, "nota": min(10, 4 + 2 * sobreposicao)})
    return json.dumps(saida)


def _frases_relevantes(texto: str, pergunta: str, maximo: int = 3) -> str:
    """Resposta extrativa: as frases do trecho com mais palavras em comum com a pergunta, na ordem original."""
    frases = re.split(r"(?<=[.!?])\s+", " ".join(texto.split()))
    alvo = _palavras(pergunta)
    notas = [(len(alvo & _palavras(f)), -i) for i, f in enumerate(frases)]
    melhores = sorted((i for i, (n, _) in enumerate(notas) if n), key=lambda i: notas[i], reverse=True)[:maximo]
    return " ".join(frases[i] for i in sorted(melhores)) if melhores else " ".join(frases[:2])


def _fake_resposta(prompt: str) -> str:
    pergunta = prompt.rsplit("PERGUNTA:", 1)[-1]
    # 1) Há trecho de protocolo no contexto: frases do primeiro trecho (o mais bem avaliado) + doc_id.
    trecho = re.search(r"\(doc_id: ([^)]+)\)\n(.*?)(?=\n\n\[Trecho|\n\nPERGUNTA:|\Z)", prompt, re.S)
    if trecho:
        texto = _frases_relevantes(trecho.group(2), pergunta)
        return (f"Segundo o protocolo interno: {texto}\nReavaliar o paciente conforme a evolução.\n"
                f"Fonte: {trecho.group(1)}")
    # 2) Só dados do prontuário: resume exames pendentes, alterados e resultados anteriores fora da faixa
    #    (quando houver) e cita a referência do prontuário.
    registro = re.search(r"prontuario:[^\n]+", prompt)
    if registro:
        dados = [l for l in prompt.splitlines() if l.startswith(("Exames pendentes:", "Exames alterados:"))
                 or (l.startswith("Resultados anteriores fora da referência:") and not l.endswith(": nenhum"))]
        return f"Conforme os dados atuais do prontuário. {' '.join(dados)}\nFonte: {registro.group(0).strip()}"
    # 3) Formato antigo "(PROT-XXX-000)" ou nenhum contexto.
    ids = re.findall(r"\((?:doc_id: )?((?:PROT|POP|LAUDO|REC)-[A-Z]*-?\d{3})\)", prompt)
    fonte = ids[0] if ids else "PROT-INFE-003"
    return ("Segundo o protocolo interno, recomenda-se seguir as etapas descritas no trecho recuperado "
            f"e reavaliar o paciente conforme a evolução.\nFonte: {fonte}")


ROTEIROS: dict[str, Callable[[str], str]] = {
    "roteador": _fake_roteador, "filtro": _fake_filtro, "resposta": _fake_resposta,
    "alerta": lambda p: "Alerta: " + p.rsplit("sobre:", 1)[-1].strip(),
    "geracao": lambda p: "Texto sintético de exemplo (modo fake).",
    "reescrita": lambda p: p.rsplit("Pergunta:", 1)[-1].strip(),  # no modo fake, a consulta é a própria pergunta
}


class FakeChatRoteirizado(BaseChatModel):
    """Chat model offline: a resposta é calculada por uma função do papel (sem rede, sem custo)."""

    papel: str = "resposta"

    @property
    def _llm_type(self) -> str:
        return f"fake-{self.papel}"

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs: Any) -> ChatResult:
        prompt = "\n".join(str(m.content) for m in messages)
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=ROTEIROS[self.papel](prompt)))])


class SaidaTruncada(ValueError):
    """A resposta parou no limite de tokens (stop_reason=max_tokens): o texto está incompleto.
    É ValueError para que os laços de nova tentativa da geração de dados tratem como resposta inválida."""


def _so_texto(resultado):
    """Os modelos Claude 5 devolvem blocos de raciocínio (thinking) junto ao texto. Mantém só o texto,
    para que parsers de JSON e de string recebam a resposta e não a lista de blocos.
    Resposta cortada no limite de tokens vira exceção: um JSON pela metade nunca segue adiante."""
    for gen in resultado.generations:
        m = gen.message
        if (m.response_metadata or {}).get("stop_reason") == "max_tokens":
            exc = SaidaTruncada(f"saída cortada em max_tokens (tokens de saída: {(m.usage_metadata or {}).get('output_tokens')})")
            exc.uso = m.usage_metadata  # a chamada foi cobrada; o teto de gasto da geração soma estes tokens
            raise exc
        if isinstance(m.content, list):
            texto = "".join(b.get("text", "") for b in m.content if isinstance(b, dict) and b.get("type") == "text")
            gen.message = AIMessage(content=texto, id=m.id, usage_metadata=m.usage_metadata,
                                    response_metadata=m.response_metadata)
    return resultado


def _claude_base():
    from langchain_anthropic import ChatAnthropic
    return ChatAnthropic


class _ClaudeTexto(_claude_base()):
    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        return _so_texto(super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs))

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        return _so_texto(await super()._agenerate(messages, stop=stop, run_manager=run_manager, **kwargs))


def get_llm(papel: str) -> BaseChatModel:
    """LLM do papel pedido, com o callback de auditoria anexado."""
    if papel not in ROTEIROS:
        raise ValueError(f"Papel desconhecido: {papel}")
    if config.LLM_MODO == "fake":
        return FakeChatRoteirizado(papel=papel, callbacks=[HANDLER])
    if papel == "resposta":
        from langchain_ollama import ChatOllama
        return ChatOllama(model=config.modelo_resposta(), base_url=config.OLLAMA_BASE_URL,
                          **config.OLLAMA_OPCOES, callbacks=[HANDLER])
    from langchain_anthropic import ChatAnthropic
    return _ClaudeTexto(model=PAPEIS_CLAUDE[papel], max_tokens=8000 if papel == "geracao" else 2048,
                        base_url=config.ANTHROPIC_BASE_URL, callbacks=[HANDLER])
