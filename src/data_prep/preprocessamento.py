# O QUE: limpa o texto bruto antes da curadoria: Unicode NFC, HTML removido, caracteres de controle
#        retirados, espaços e quebras normalizados e unidades laboratoriais padronizadas.
# POR QUE: R1 (preprocessing dos dados de treino). Texto sujo gera exemplos duplicados e
#          unidades escritas de três formas ("mg/dl", "mg/dL", "MG/DL") que o modelo aprende como
#          coisas diferentes.
# ABORDAGEM: BeautifulSoup só quando há marcação HTML [fora das aulas: remoção de HTML de textos
#            baixados do MedQuAD]; regex para o resto; tabela fixa de unidades.
# IMPACTO: a saída alimenta curadoria.py; o mesmo texto limpo é o que vira texto de treino.

import re
import unicodedata

from bs4 import BeautifulSoup

UNIDADES = {
    "mg/dl": "mg/dL", "g/dl": "g/dL", "ng/ml": "ng/mL", "pg/ml": "pg/mL",
    "mg/l": "mg/L", "mmol/l": "mmol/L", "meq/l": "mEq/L", "ui/l": "UI/L",
}
_PADRAO_UNIDADE = re.compile(r"(?<![\w/])(" + "|".join(re.escape(u) for u in UNIDADES) + r")(?![\w/])", re.I)
_CONTROLE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_ESPACOS = re.compile(r"[ \t ]+")


_TAG_BLOCO = re.compile(r"</?(?:p|div|br|li|ul|ol|h[1-6]|tr|table)\b[^>]*>", re.I)


def remover_html(texto: str) -> str:
    """Tags de bloco viram quebra de linha; tags inline (b, i, span) somem sem quebrar a palavra."""
    if "<" in texto and ">" in texto:
        marcado = _TAG_BLOCO.sub("\n", texto)
        return BeautifulSoup(marcado, "html.parser").get_text("")
    return texto


def normalizar_unidades(texto: str) -> str:
    return _PADRAO_UNIDADE.sub(lambda m: UNIDADES[m.group(1).lower()], texto)


def limpar_texto(texto: str) -> str:
    """Devolve o texto limpo. Idempotente: limpar_texto(limpar_texto(x)) == limpar_texto(x)."""
    texto = unicodedata.normalize("NFC", texto)
    texto = remover_html(texto)
    texto = _CONTROLE.sub("", texto)
    texto = texto.replace("\r\n", "\n").replace("\r", "\n")
    linhas = [_ESPACOS.sub(" ", linha).strip() for linha in texto.split("\n")]
    texto = "\n".join(linhas)
    texto = re.sub(r"\n{3,}", "\n\n", texto).strip()
    return normalizar_unidades(texto)
