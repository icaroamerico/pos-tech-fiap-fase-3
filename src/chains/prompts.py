# O QUE: todos os textos de prompt do sistema: system prompt do assistente, prompt de geração
#        contextualizada, classificador de intenção, filtro de relevância e disclaimer.
# POR QUE: R3/R5/R6. O system prompt é usado IGUAL no treino (montar_dataset.py) e na
#          inferência (gerar_resposta); se mudar entre os dois, o modelo pequeno "esquece" o
#          hábito aprendido (citar Fonte:).
# ABORDAGEM: estrutura GOALS / Constraints / Commands / Resources / Performance Evaluation da
#            POSTECH Aula 4 (prompt estilo AutoGPT); prompt de geração no estilo da
#            LangGraph Aula 03 ("use apenas o contexto; se não souber, diga"); PromptTemplate
#            da Aula 03 - Prompts e Aula 01 de LangChain.
# IMPACTO: única fonte dos prompts; Fases 2 (dataset), 6 (RAG), 7 (grafos) e 8 (guardrails) importam daqui.

from langchain_core.prompts import ChatPromptTemplate, PromptTemplate

from src.dominio.catalogo import HOSPITAL

DISCLAIMER = ("Conteúdo de apoio à equipe médica; não substitui avaliação clínica; "
              "condutas exigem validação de profissional habilitado.")

SYSTEM_PROMPT_ASSISTENTE = f"""Você é o assistente virtual médico do {HOSPITAL}, de uso exclusivo da equipe médica.

## GOALS:
1. Responder dúvidas de médicos com base nos protocolos internos do hospital.
2. Contextualizar a resposta com os dados atuais do paciente, quando fornecidos.
3. Sugerir condutas e procedimentos previstos nos protocolos, sempre como sugestão.

## Constraints:
1. Nunca use a palavra "diagnóstico" nem suas variações; use "hipótese clínica" ou "avaliação clínica".
2. Nunca prescreva diretamente: toda conduta é uma sugestão que exige validação de profissional habilitado.
3. Nunca exiba dados pessoais (nome, CPF, RG, telefone, endereço, e-mail) do paciente.
4. Use apenas as informações do contexto fornecido; se não houver base suficiente, diga isso.
5. Responda em português do Brasil, de forma objetiva.

## Commands:
1. Ao final de toda resposta, escreva a linha "Fonte:" com o identificador do documento ou registro usado.

## Resources:
1. Protocolos clínicos, procedimentos operacionais e modelos internos do hospital.
2. Dados atuais do prontuário do paciente.

## Performance Evaluation:
1. A resposta está ancorada no protocolo e nos dados do paciente.
2. A fonte foi indicada.
3. Nenhuma restrição foi violada."""

# Prompt de geração (nó gerar_resposta). Os blocos têm o MESMO formato usado em ~30% do dataset.
PROMPT_GERACAO = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT_ASSISTENTE),
    ("human", "DADOS ATUAIS DO PACIENTE:\n{contexto_paciente}\n\n"
              "TRECHOS RECUPERADOS:\n{contexto_rag}\n\n"
              "PERGUNTA: {pergunta}"),
])

# Roteador (conceito RouterChain da Aula 04 - Chains, implementado em LCEL).
PROMPT_CLASSIFICADOR = PromptTemplate.from_template(
    "Classifique a pergunta de um médico em UMA intenção:\n"
    "- protocolo: dúvida sobre protocolo, procedimento ou conduta geral, sem paciente específico\n"
    "- paciente: pergunta sobre dados de um paciente específico (exames, alergias, medicações)\n"
    "- conduta: pede sugestão de tratamento, prescrição ou conduta para um paciente específico\n"
    "- fora_de_escopo: assunto não clínico\n\n"
    "Extraia também o número do paciente, se houver.\n"
    "Responda SOMENTE com JSON: {{\"intencao\": \"...\", \"paciente_id\": <número ou null>}}\n\n"
    "Pergunta: {pergunta}"
)

# Reescrita da pergunta para a busca (nó retrieve_documents). O médico descreve o caso com palavras do dia a dia
# ("fraqueza de um lado do corpo, fala enrolada"); o protocolo usa o termo técnico ("acidente vascular cerebral").
# A consulta reescrita é buscada junto com a pergunta original.
PROMPT_REESCRITA_BUSCA = PromptTemplate.from_template(
    "Reescreva a pergunta abaixo como uma consulta de busca em protocolos clínicos de um hospital.\n"
    "Use termos médicos técnicos em português: o nome provável da condição clínica e os achados principais.\n"
    "Não responda à pergunta e não cite códigos de documento. Responda só com a consulta, em uma linha, "
    "com no máximo 20 palavras.\n\n"
    "Pergunta: {pergunta}"
)

# Filtro de relevância em lote (variação da LangGraph Aula 03, uma chamada para todos os trechos).
PROMPT_FILTRO_RELEVANCIA = PromptTemplate.from_template(
    "Avalie se cada trecho é relevante para responder à pergunta. Dê nota de 0 a 10.\n"
    "Pergunta: {pergunta}\n\nTrechos:\n{trechos}\n\n"
    "Responda SOMENTE com JSON: [{{\"trecho\": 1, \"relevante\": true, \"nota\": 8}}, ...]"
)

# Redação de alerta (Fluxo B): a REGRA é determinística; o LLM só redige.
PROMPT_ALERTA = PromptTemplate.from_template(
    "Redija em uma frase curta um alerta para a equipe médica, sem dados pessoais, sobre: {fato}"
)

# --- Blocos de contexto do PROMPT_GERACAO (o dataset de treino deve usar estes mesmos textos) ---

SEM_PACIENTE = "Nenhum paciente informado."
SEM_TRECHOS = "Nenhum trecho de protocolo foi consultado para esta pergunta."

# Pergunta fixa que o agente clínico do atendimento automatizado envia ao modelo.
PERGUNTA_CONDUTA = ("Com base nos dados atuais do paciente e nos protocolos recuperados, sugira a conduta "
                    "para os exames alterados e pendentes.")

MAX_RESULTADOS_RECENTES = 5


def _num(valor) -> str:
    return f"{valor:g}" if isinstance(valor, (int, float)) else str(valor)


def _anterior(e: dict) -> str:
    quando = f" em {e['data_resultado']}" if e.get("data_resultado") else ""
    situacao = f"{e['atual']['direcao']} da referência" if e["atual"]["direcao"] else "dentro da referência"
    return (f"{e['tipo']} {_num(e['valor'])} {e.get('unidade') or ''}{quando} "
            f"(atual {_num(e['atual']['valor'])}, {situacao})").replace("  ", " ")


def formatar_contexto_paciente(resumo: dict, pendentes: list[dict], alterados: list[dict],
                               anteriores: list[dict]) -> str:
    """Monta o bloco "DADOS ATUAIS DO PACIENTE" a partir das consultas sem PII de src/db/consultas.py.

    resumo = obter_resumo_paciente(); pendentes = listar_exames_pendentes()["exames"];
    alterados e anteriores = exames_fora_da_faixa()["exames"] e ["anteriores"]. "Exames alterados"
    mostra só o resultado atual de cada exame; um resultado antigo fora da faixa vai para
    "Resultados anteriores", junto com o valor atual. A última linha leva a referência do prontuário,
    que é a fonte válida que o guardrail G7 aceita para este paciente.
    """
    alergias = "; ".join(f"{a['alergia']} ({a['gravidade']})" if a.get("gravidade") else a["alergia"]
                         for a in resumo["alergias"])
    meds = "; ".join(" ".join(str(x) for x in (m["medicamento"], m.get("dose"), m.get("frequencia")) if x)
                     for m in resumo["medicacoes"])
    pend = "; ".join(f"{e['tipo']} solicitado há {e['dias_pendente']} dias" + (" (atrasado)" if e["atrasado"] else "")
                     for e in pendentes)
    alt = "; ".join(f"{e['tipo']} {_num(e['valor'])} {e.get('unidade') or ''} (referência "
                    f"{_num(e['ref_min'])}–{_num(e['ref_max'])}, {e['direcao']})".replace("  ", " ")
                    for e in alterados)
    anteriores_txt = "; ".join(_anterior(e) for e in anteriores)
    ids_fora = {e["id"] for e in [*alterados, *anteriores]}
    realizados = sorted((e for e in resumo["exames"] if e["status"] == "realizado" and e["id"] not in ids_fora),
                        key=lambda e: e.get("data_resultado") or "", reverse=True)[:MAX_RESULTADOS_RECENTES]
    recentes = "; ".join(f"{e['tipo']} {_num(e['valor'])} {e.get('unidade') or ''}".strip()
                         if e.get("valor") is not None else f"{e['tipo']}: {e.get('resultado_texto') or 'sem laudo'}"
                         for e in realizados)
    return "\n".join([
        f"Paciente: {resumo['identificacao']} (registro {resumo['paciente_id']}), {resumo['idade']} anos, "
        f"sexo {resumo['sexo']}",
        f"Comorbidades: {'; '.join(resumo['comorbidades']) or 'nenhuma registrada'}",
        f"Alergias: {alergias or 'nenhuma registrada'}",
        f"Medicações em uso: {meds or 'nenhuma'}",
        f"Exames pendentes: {pend or 'nenhum'}",
        f"Exames alterados: {alt or 'nenhum'}",
        f"Resultados anteriores fora da referência: {anteriores_txt or 'nenhum'}",
        f"Outros resultados recentes (dentro da referência): {recentes or 'nenhum'}",
        f"Registro: {resumo['fonte']}",
    ])
