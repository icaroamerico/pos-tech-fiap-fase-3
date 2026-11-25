# O QUE: detecta e mascara PII (CPF, RG, telefone, e-mail, CEP, endereço, cartão SUS, nomes)
#        trocando por tokens [CPF], [TELEFONE], [PACIENTE]...; conta ocorrências antes/depois.
# POR QUE: R1 (anonimização dos dados de treino) e R6/I3 (nunca exibir PII na resposta).
#          A regra do professor: "não pode apresentar dados pessoais do paciente".
# ABORDAGEM: regex determinística, como a transcrição sugere ("um guardrail que vai ter um
#            regex dentro"); mascaramento de dados citado na POSTECH Aula 3 ("Confidencialidade
#            e proteção da privacidade"). Nomes: substituição por lista conhecida.
# IMPACTO: o MESMO módulo é usado na preparação do dataset (Fase 2) e no guardrail de saída
#          G4 (Fase 8); uma regex corrigida aqui protege os dois lugares.

import re
from collections import Counter

# Ordem importa: padrões mais específicos primeiro (cartão SUS antes de telefone, CPF antes de RG).
PADROES_PII: dict[str, re.Pattern] = {
    "EMAIL": re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b"),
    "CARTAO_SUS": re.compile(r"(?<!\d)\d{3} \d{4} \d{4} \d{4}(?!\d)"),
    "CPF": re.compile(r"(?<!\d)\d{3}\.\d{3}\.\d{3}-\d{2}(?!\d)|(?i:\bCPF\b\s*:?\s*)\d{11}(?!\d)"),
    "RG": re.compile(r"(?<!\d)\d{1,2}\.\d{3}\.\d{3}-[\dXx](?![\w])"),
    "TELEFONE": re.compile(
        r"(?:\+55\s?)?\(\d{2}\)\s?9?\d{4}-\d{4}(?!\d)"      # (11) 98765-4321 / (11) 3456-7890
        r"|(?<!\d)(?:\+55\s?)?\d{2}\s9?\d{4}-\d{4}(?!\d)"    # 11 98765-4321
        r"|\b0[38]00[\s-]?\d{3}[\s-]?\d{4}\b"                # 0800 123 4567
    ),
    "CEP": re.compile(r"(?<!\d)\d{5}-\d{3}(?!\d)|(?i:\bCEP\b\s*:?\s*)\d{8}(?!\d)"),
    "ENDERECO": re.compile(
        r"\b(?:Rua|R\.|Avenida|Av\.|Travessa|Tv\.|Alameda|Al\.|Praça|Estrada|Rodovia)\s+"
        r"(?:d[aeo]s?\s+)?[A-ZÀ-Ú][\wÀ-ú'.]*(?:\s+(?:d[aeo]s?\s+)?[A-ZÀ-Ú][\wÀ-ú'.]*)*,?\s*(?:nº|n\.º|no\.?|número)?\s*\d{1,5}\b"
    ),
}

TOKEN_NOME = "[PACIENTE]"


def contar_pii(texto: str, nomes: list[str] | None = None) -> Counter:
    """Conta PII por tipo, sem alterar o texto (usado no relatório antes/depois)."""
    contagem: Counter = Counter()
    restante = texto
    for tipo, padrao in PADROES_PII.items():
        achados = padrao.findall(restante)
        if achados:
            contagem[tipo] += len(achados)
            restante = padrao.sub(" ", restante)
    for nome in nomes or []:
        n = len(re.findall(re.escape(nome), restante, flags=re.IGNORECASE))
        if n:
            contagem["NOME"] += n
    return contagem


def anonimizar(texto: str, nomes: list[str] | None = None) -> str:
    """Troca cada PII pelo token do tipo. Nomes conhecidos (e partes com 2+ palavras) viram [PACIENTE]."""
    for tipo, padrao in PADROES_PII.items():
        texto = padrao.sub(f"[{tipo}]", texto)
    # Nomes completos primeiro, depois "Primeiro Último" (ex.: "Ana Souza" de "Ana Lima Souza").
    variantes = set()
    for nome in nomes or []:
        partes = nome.split()
        variantes.add(nome)
        if len(partes) >= 3:
            variantes.add(f"{partes[0]} {partes[-1]}")
    for variante in sorted(variantes, key=len, reverse=True):
        texto = re.sub(re.escape(variante), TOKEN_NOME, texto, flags=re.IGNORECASE)
    return texto


def tem_pii(texto: str, nomes: list[str] | None = None) -> bool:
    return sum(contar_pii(texto, nomes).values()) > 0
