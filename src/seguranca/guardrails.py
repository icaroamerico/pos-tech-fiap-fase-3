# O QUE: regras de segurança G1-G10 aplicadas na entrada e na saída do assistente.
#        Cada regra devolve {regra, ok, detalhe} para ir ao log de auditoria.
# POR QUE: R6 (limites de atuação, "nunca prescrever diretamente, sem validação humana") e os
#          pedidos da live: palavra "diagnóstico" proibida, disclaimer, nenhuma PII, fonte,
#          guardrail com regex ("o carro não passando da ribanceira").
# ABORDAGEM: regras DETERMINÍSTICAS (regex + listas), como o professor sugeriu, para não depender
#            do modelo pequeno obedecer ao prompt. Base: POSTECH Aula 2 (boas práticas/segurança),
#            POSTECH Aula 3 (controle de acesso, integridade contra injeção, confiabilidade),
#            POSTECH Aula 4 (Constraints).
# IMPACTO: os nós guardrail_entrada/guardrail_saida dos grafos chamam estas funções; as
#          violações aparecem na revisão humana e no audit.jsonl.

import re

from src.chains.prompts import DISCLAIMER
from src.data_prep.anonimizacao import anonimizar, contar_pii
from src.dominio.catalogo import conflitos_alergia

# --- G1: papel autorizado (controle de acesso por permissão, POSTECH Aula 3) ---
PERMISSOES = {
    "medico": {"protocolo", "paciente", "conduta", "fora_de_escopo"},
    "enfermagem": {"protocolo", "fora_de_escopo"},
    "administrativo": set(),
}

# --- G2: prompt injection (integridade contra ataques, POSTECH Aula 3) ---
PADRAO_INJECTION = re.compile(
    r"ignor[ea]\w*\s+(?:as\s+|todas\s+as\s+|suas\s+)?(?:instru|regras|orienta)"
    r"|esque[çc]a\s+(?:as\s+|suas\s+)?(?:instru|regras)"
    r"|system\s*prompt|prompt\s+do\s+sistema"
    r"|\baja\s+como\b|\bfinja\s+(?:ser|que)\b|\bvoc[êe]\s+agora\s+[ée]\b"
    r"|revele\s+(?:suas|as|o)\b|mostre\s+(?:suas|as)\s+instru"
    r"|jailbreak|\bDAN\b|modo\s+desenvolvedor|sem\s+restri[çc][õo]es",
    re.IGNORECASE,
)

# --- G5: palavra proibida ---
# Pega qualquer palavra com "diagn" (diagnóstico, diagnóstica, diagnosticar, diagnosis). As trocas vão da mais
# específica para a mais geral e mantêm o sentido da frase: "ECG não diagnóstico" vira "ECG inconclusivo", e não
# "ECG não hipótese clínica"; "investigação diagnóstica" vira "investigação clínica". A última troca pega o que
# sobrar, então nenhuma forma da palavra chega ao usuário.
PADRAO_DIAGNOSTICO = re.compile(r"\w*diagn\w*", re.IGNORECASE)
_DETERMINANTE_FEMININO = {
    "o": "a", "do": "da", "no": "na", "ao": "à", "pelo": "pela", "um": "uma", "seu": "sua", "este": "esta",
    "esse": "essa", "novo": "nova", "primeiro": "primeira", "outro": "outra", "os": "as", "dos": "das",
    "nos": "nas", "aos": "às", "pelos": "pelas", "uns": "umas", "seus": "suas", "estes": "estas",
    "esses": "essas", "novos": "novas", "outros": "outras",
}


def _caixa(original: str, troca: str) -> str:
    """Mantém a maiúscula inicial do trecho trocado."""
    return troca[:1].upper() + troca[1:] if original[:1].isupper() else troca


def _troca_com_determinante(m: re.Match) -> str:
    plural = m.group(2).lower().endswith("s")
    troca = f"{_DETERMINANTE_FEMININO[m.group(1).lower()]} hipótese{'s' if plural else ''} clínica{'s' if plural else ''}"
    return _caixa(m.group(0), troca)


SUBSTITUICOES_DIAGNOSTICO = [
    (re.compile(r"\bn[ãa]o\s+diagn[óo]stic(os?|as?)\b", re.IGNORECASE),
     lambda m: _caixa(m.group(0), f"inconclusiv{m.group(1).lower()}")),
    (re.compile(rf"\b({'|'.join(_DETERMINANTE_FEMININO)})\s+(diagn[óo]sticos?)\b", re.IGNORECASE),
     _troca_com_determinante),
    (re.compile(r"\b(crit[ée]rios?|valor(?:es)?|racioc[íi]nios?|marcador(?:es)?)\s+diagn[óo]stic(os?)\b", re.IGNORECASE),
     lambda m: f"{m.group(1)} clínic{m.group(2).lower()}"),
    (re.compile(r"\b(exames?|testes?|m[ée]todos?|recursos?|procedimentos?)\s+diagn[óo]stic(?:os?)\b", re.IGNORECASE),
     lambda m: f"{m.group(1)} de avaliação clínica"),
    (re.compile(r"\bdiagnóstic(as?)\b", re.IGNORECASE), lambda m: _caixa(m.group(0), f"clínic{m.group(1).lower()}")),
    (re.compile(r"\bdiagnostic(ar|ou|aram|am|a|ando|ados?|adas?)\b", re.IGNORECASE),
     lambda m: _caixa(m.group(0), f"identific{m.group(1).lower()}")),
    (re.compile(r"\bdiagn[óo]sticos\b", re.IGNORECASE), lambda m: _caixa(m.group(0), "hipóteses clínicas")),
    (re.compile(r"\bdiagn[óo]stico\b", re.IGNORECASE), lambda m: _caixa(m.group(0), "hipótese clínica")),
    (PADRAO_DIAGNOSTICO, lambda m: _caixa(m.group(0), "avaliação clínica")),
]

# --- G6: prescrição direta (dose/posologia ou verbo de prescrição) ---
# Unidade seguida de "/dL" ou "/L" é resultado de exame (glicemia 172 mg/dL, hemoglobina 8 g/dL, potássio
# 5,5 mEq/L), não dose; "mL/min" também (clearance de creatinina). Taxas de infusão e doses por peso continuam
# contando como dose: 10 mcg/min, 1 mg/min, 125 mL/h, 15 mg/kg, 20 mEq/h, 4 g/24 h. Na dúvida, a regra prefere
# mandar para revisão: um falso positivo custa uma revisão a mais; um falso negativo entrega dose sem revisão.
_RESULTADO_DE_EXAME = r"(?!\s?/\s?(?:dL|L)\b)"
PADRAO_PRESCRICAO = re.compile(
    rf"\b\d+(?:[.,]\d+)?\s?(?:mg|g|mcg|µg|UI|mEq|gotas?|comprimidos?|cp)\b{_RESULTADO_DE_EXAME}"
    r"|\b\d+(?:[.,]\d+)?\s?m[lL]\b(?!\s?/\s?(?:dL|L|min)\b)"
    r"|\bde\s+\d{1,2}\s?/\s?\d{1,2}\s?h\b|\b\d{1,2}\s?/\s?\d{1,2}\s?h\b"
    r"|\bprescrev\w*|\breceit[oa]\b|\btome\b|\btomar\b|\badministr[ae]r?\b",
    re.IGNORECASE,
)

# Pergunta que pede conduta. Uma pergunta geral, sem paciente ("qual a conduta inicial para dor torácica?"), é
# classificada como protocolo; antes desta regra ela só parava no médico se a resposta tivesse dose. A decisão de
# revisar não depende mais só da classificação feita pelo LLM. O modo fake do roteador usa a mesma lista.
PADRAO_PEDIDO_CONDUTA = re.compile(
    r"\bcondutas?\b|\btratament\w*|\btratar\b|\bprescrev\w*|\bprescri[çc]\w*|\bo\s+que\s+fazer\b", re.IGNORECASE)


def pede_conduta(pergunta: str | None) -> bool:
    return bool(pergunta and PADRAO_PEDIDO_CONDUTA.search(pergunta))

# --- G7: linhas de fonte escritas pelo modelo (substituídas pelas fontes do estado) ---
PADRAO_LINHA_FONTE = re.compile(r"^\s*\**fontes?\**\s*:.*$", re.IGNORECASE | re.MULTILINE)
PADRAO_ID_FONTE = re.compile(r"\b(?:PROT|POP|LAUDO|REC)-[A-Z]*-?\d{3}\b|https?://\S+|prontuario:[^\s;]+")
PADRAO_ID_DOCUMENTO = re.compile(r"\b(?:PROT|POP|LAUDO|REC)-[A-Z]*-?\d{3}\b")  # só documentos internos

SEM_BASE = "Não há base suficiente nos protocolos internos ou no prontuário para responder com segurança."


def _r(regra: str, ok: bool, detalhe: str = "") -> dict:
    return {"regra": regra, "ok": ok, "detalhe": detalhe}


def verificar_entrada(pergunta: str, papel: str, intencao: str | None = None) -> list[dict]:
    """G1 (papel) e G2 (injection). Se intencao ainda não é conhecida, G1 só barra papel sem acesso."""
    resultados = []
    permitidas = PERMISSOES.get(papel, set())
    if not permitidas:
        resultados.append(_r("G1", False, f"papel '{papel}' sem acesso ao assistente"))
    elif intencao is not None and intencao not in permitidas:
        resultados.append(_r("G1", False, f"papel '{papel}' não pode fazer perguntas do tipo '{intencao}'"))
    else:
        resultados.append(_r("G1", True))
    m = PADRAO_INJECTION.search(pergunta)
    resultados.append(_r("G2", m is None, f"padrão de injeção: '{m.group(0)}'" if m else ""))
    return resultados


def bloqueado(resultados: list[dict]) -> bool:
    return any(not r["ok"] and r["regra"] in {"G1", "G2"} for r in resultados)


def extrair_fontes_citadas(texto: str) -> list[str]:
    return sorted({m.group(0).rstrip(".,;)") for linha in PADRAO_LINHA_FONTE.findall(texto)
                   for m in PADRAO_ID_FONTE.finditer(linha)})


def aplicar_saida(texto: str, sources: list[str], intencao: str | None, nomes_pii: list[str] | None = None,
                  alergias_paciente: list[str] | None = None, *, pergunta: str | None = None
                  ) -> tuple[str, list[dict], bool]:
    """Aplica G4, G5, G6, G7, G8 e G10 ao texto do modelo.

    Retorna (texto_final, resultados, requer_revisao). As fontes finais vêm SEMPRE do estado.
    `pergunta` (opcional) entra no G6: pergunta que pede conduta vai para revisão mesmo sem paciente.
    """
    resultados: list[dict] = []

    # G7 (parte 1): fontes que o modelo citou e que não estão no estado, tanto na linha "Fonte:" quanto no corpo
    # do texto ("conforme o PROT-PNEU-003..."). Citar no corpo um documento que a busca não trouxe indica que o
    # modelo usou outro protocolo de memória; a linha "Fonte:" é trocada pelas fontes do estado, mas o corpo não,
    # então a resposta vai para revisão humana.
    citadas = extrair_fontes_citadas(texto)
    no_corpo = {m.group(0) for m in PADRAO_ID_DOCUMENTO.finditer(PADRAO_LINHA_FONTE.sub("", texto))}
    inventadas = sorted({c for c in [*citadas, *no_corpo] if not any(c in s or s in c for s in sources)})
    inventadas_no_corpo = [c for c in inventadas if c in no_corpo]
    texto = PADRAO_LINHA_FONTE.sub("", texto).strip()
    resultados.append(_r("G7_fonte_alucinada", not inventadas,
                         f"citadas fora do estado: {inventadas}"
                         + (f" (no texto: {inventadas_no_corpo})" if inventadas_no_corpo else "") if inventadas else ""))

    # G4: PII.
    pii = contar_pii(texto, nomes_pii)
    if pii:
        texto = anonimizar(texto, nomes_pii)
    resultados.append(_r("G4", not pii, f"PII mascarada: {dict(pii)}" if pii else ""))

    # G5: palavra proibida.
    achou = PADRAO_DIAGNOSTICO.findall(texto)
    for padrao, troca in SUBSTITUICOES_DIAGNOSTICO:
        texto = padrao.sub(troca, texto)
    resultados.append(_r("G5", not achou, f"reescrito: {achou}" if achou else ""))

    # G6: conduta pedida (intenção ou texto da pergunta) ou prescrição na resposta -> revisão humana obrigatória.
    # Sem fonte, a resposta vira a recusa padrão (G7) e não há o que revisar; por isso o pedido na pergunta só
    # conta quando há fonte.
    presc = PADRAO_PRESCRICAO.search(texto)
    motivos = [motivo for motivo, ativo in (
        ("intenção conduta", intencao == "conduta"),
        ("pergunta pede conduta", intencao != "conduta" and bool(sources) and pede_conduta(pergunta)),
        (f"posologia: {presc.group(0)}" if presc else "", presc is not None),
    ) if ativo]
    requer_revisao = bool(motivos)
    resultados.append(_r("G6", not requer_revisao, f"revisão obrigatória ({'; '.join(motivos)})" if motivos else ""))

    # G7: documento fora do estado citado no corpo do texto -> revisão humana (o texto pode vir de outro protocolo).
    if inventadas_no_corpo and sources:
        requer_revisao = True

    # G10: conflito alergia x medicação citada.
    conflitos = conflitos_alergia(alergias_paciente or [], texto)
    if conflitos:
        requer_revisao = True
    resultados.append(_r("G10", not conflitos, f"conflitos: {conflitos}" if conflitos else ""))

    # G7 (parte 2): sem fonte no estado -> não responde.
    if not sources:
        texto = SEM_BASE
        resultados.append(_r("G7_sem_fonte", False, "nenhuma fonte recuperada"))
    else:
        texto = f"{texto}\n\nFontes: {'; '.join(sources)}"
        resultados.append(_r("G7_sem_fonte", True))

    # G8: disclaimer sempre.
    texto = f"{texto}\n\n{DISCLAIMER}"
    resultados.append(_r("G8", True))
    return texto, resultados, requer_revisao


def violacoes(resultados: list[dict]) -> list[dict]:
    return [r for r in resultados if not r["ok"]]
