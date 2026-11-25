# O QUE: gera, via LLM auxiliar (Claude Haiku, papel "geracao"), o conteúdo interno fictício do
#        Hospital Escola FIAP (protocolos, POPs, laudos, receitas), perguntas e respostas sobre eles,
#        perguntas com contexto de paciente e a tradução PT-BR do MedQuAD.
# POR QUE: R1 (dados internos do hospital para o fine-tuning). Sem dados próprios, o modelo não
#          aprende protocolos do hospital; por isso o texto é gerado e não copiado de fontes externas.
# ABORDAGEM: híbrido. O LLM escreve o texto livre com marcadores ({NOME}, {CPF}...); o Python
#            preenche com GeradorPII (seed fixa) e conta cada valor inserido, para que a contagem
#            "antes" da anonimização seja exata. Cada documento tem um tema próprio (catálogo), a
#            resposta só é aceita como JSON válido e sem texto de conversa do modelo, e toda etapa é
#            retomável: o que já existe não é pago de novo. Cada etapa paga exige --confirmar.
# IMPACTO: data/raw/documentos/ (com PII, gitignored), data/processed/qa_brutas.jsonl (entrada da
#          curadoria), data/processed/medquad_pt.jsonl, analise/relatorios/geracao.json (chamadas,
#          tokens, gasto estimado e falhas) e docs/dados/prompts_geracao/ (prompts usados).
#
# Uso (cada etapa paga):
#   python -m src.data_prep.gerar_sinteticos docs --confirmar
#   python -m src.data_prep.gerar_sinteticos qa --confirmar
#   python -m src.data_prep.gerar_sinteticos medquad --confirmar
# Sem --confirmar, imprime a estimativa de chamadas e sai.

import argparse
import hashlib
import json
import random
import re
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import config
from src.data_prep.medquad import SAIDA as MEDQUAD_SAIDA
from src.data_prep.pii_falsa import GeradorPII
from src.dominio.catalogo import (HOSPITAL, MODELOS_LAUDO, MODELOS_RECEITA, POPS, PROTOCOLO_POR_COMORBIDADE,
                                  PROTOCOLOS)

SEED = 42
RAW_DOCS = config.RAIZ / "data" / "raw" / "documentos"
SYN_DOCS = config.RAIZ / "data" / "synthetic" / "documentos"
QA_BRUTAS = config.RAIZ / "data" / "processed" / "qa_brutas.jsonl"
PROMPTS_DIR = config.RAIZ / "docs" / "dados" / "prompts_geracao"
RELATORIO_GERACAO = config.RAIZ / "analise" / "relatorios" / "geracao.json"
DATA_DOC = "2026-11-18"
VERSAO = "1.0"

MARCADORES = re.compile(r"\{(NOME|CPF|RG|TELEFONE|EMAIL|CEP|ENDERECO|CARTAO_SUS)\}")

# Quantidades: protocolo, POP, laudo e receita vêm do catálogo (um tema por documento).
QTD_POPS = len(POPS)
QTD_LAUDOS = len(MODELOS_LAUDO)
QTD_RECEITAS = len(MODELOS_RECEITA)
PERGUNTAS_POR_PROTOCOLO = 10
PERGUNTAS_POR_OUTRO_DOC = 2
PACIENTES_CONTEXTUAIS = 50  # o banco tem 50 pacientes: uma pergunta por paciente
LOTE_MEDQUAD = 5
TRABALHADORES = 6  # chamadas simultâneas ao Claude; a ordem dos resultados é preservada

# Referência de preço por 1M de tokens do modelo de geração (Haiku 5.5), usada só para o teto de gasto.
PRECO_ENTRADA_USD_POR_M = 0.10
PRECO_SAIDA_USD_POR_M = 0.50

PROMPT_DOCUMENTO = """Você escreve documentos internos fictícios do {hospital}, para treinar um assistente médico.
Tipo: {tipo}. {instrucao_tipo}
Escreva em português do Brasil, com linguagem técnica e objetiva, sem nenhum dado real de pessoa.
{instrucao_marcadores}
Responda SOMENTE com JSON: {{"titulo": "...", "corpo": "..."}}
O corpo é o texto do documento (pode usar Markdown). Não escreva nada antes ou depois do JSON."""

INSTRUCAO = {
    "protocolo": "Tema fixo: {titulo}. Inclua indicação, critérios, condutas por etapa, medicamentos e doses de referência, exames e critérios de encaminhamento.",
    "pop": "Procedimento operacional padrão com tema fixo: {titulo}. Descreva objetivo, abrangência, responsáveis, materiais, passos numerados, registros e cuidados de segurança.",
    "laudo": "Modelo de documento com tema fixo: {titulo}. Inclua cabeçalho, campos a preencher, texto-padrão de achados normais, exemplos de achados alterados, conclusão e assinatura.",
    "receita": "Modelo de receita com tema fixo: {titulo}. Inclua identificação do paciente, cada medicamento com dose, via, frequência e duração de referência, orientações ao paciente, sinais de alerta para retorno e assinatura.",
}
MARCADORES_TEXTO = ("Para documentos de laudo e receita, inclua campos de identificação do paciente usando os marcadores "
                    "exatos {NOME}, {CPF}, {RG}, {TELEFONE}, {EMAIL}, {CEP}, {ENDERECO} e {CARTAO_SUS}. "
                    "Use pelo menos três marcadores diferentes. Não invente valores: escreva só o marcador.")
SEM_MARCADORES = "Não use marcadores de identificação de paciente."

PROMPT_PERGUNTAS = """A partir do documento abaixo do {hospital}, escreva {n} perguntas que um médico faria sobre o conteúdo,
com respostas curtas e fiéis ao texto. Não use informação que não esteja no documento.
Responda SOMENTE com JSON: [{{"pergunta": "...", "resposta": "..."}}]

DOCUMENTO ({doc_id}):
{texto}"""

PROMPT_CONTEXTUAL = """Você é um médico do {hospital} escrevendo uma pergunta sobre um paciente real do hospital, já anonimizado.
Use os dados do paciente e o trecho do protocolo. A resposta deve usar os dados do paciente (exames, alergias,
medicações) e o protocolo; diga explicitamente quando um dado não estiver no contexto. Não use "diagnóstico".
Responda SOMENTE com JSON: {{"pergunta": "...", "resposta": "..."}}

DADOS ATUAIS DO PACIENTE:
{contexto}

TRECHO DO PROTOCOLO ({doc_id}):
{trecho}"""

PROMPT_TRADUCAO = """Traduza para português do Brasil cada par de pergunta e resposta abaixo, de um texto médico em inglês.
Mantenha nomes de medicamentos, exames e doenças corretos. Não resuma e não acrescente informação.
Responda SOMENTE com JSON: [{{"id": "...", "pergunta": "...", "resposta": "..."}}], repetindo o id de cada item.

{itens}"""

MEDQUAD_PT = config.RAIZ / "data" / "processed" / "medquad_pt.jsonl"

# Texto de conversa do modelo que não pode entrar num documento (ex.: "Posso convertê-lo para JSON se precisar").
_META_TEXTO = re.compile(r"```|posso (convert|reformat|ajust|adapt|gerar outr)|formato json|em json|"
                         r"gerei (o|a|um|uma) |espero que (isso|este|esta)|caso (queira|prefira)|se preferir,? posso",
                         re.I)

FALHAS: list[str] = []  # itens pulados por resposta inválida; a execução segue e o relatório mostra quantos


class RespostaInvalida(ValueError):
    """Resposta sem JSON válido ou com texto que não pode virar documento."""


class TetoAtingido(RuntimeError):
    """Gasto estimado chegou ao teto: a execução para inteira (não é falha de um item)."""


def _tentar(fn, *args):
    """Resultado de fn ou a exceção, para que a falha de um item (rede, formato) não derrube o lote.
    O teto de gasto sobe: ele precisa parar tudo."""
    try:
        return fn(*args)
    except TetoAtingido:
        raise
    except Exception as exc:  # registrado em FALHAS pelo chamador
        return exc


def _json(texto: str):
    """Primeiro objeto ou lista JSON do texto. Ignora cercas Markdown e qualquer texto depois do JSON."""
    limpo = re.sub(r"^```(?:json)?\s*", "", texto.strip())
    inicios = [i for i in (limpo.find("{"), limpo.find("[")) if i >= 0]
    if not inicios:
        raise RespostaInvalida(f"resposta sem JSON; início: {texto[:120]!r}")
    try:
        obj, _ = json.JSONDecoder().raw_decode(limpo[min(inicios):])
    except json.JSONDecodeError as exc:
        raise RespostaInvalida(f"JSON inválido ({exc.msg}); início: {texto[:120]!r}") from exc
    return obj


def _chamar_json(llm, prompt: str, tentativas: int = 3, validar=None):
    """Chama o LLM e interpreta JSON; repete se a resposta vier fora do formato, cortada ou reprovada em validar."""
    ultimo_erro = None
    for _ in range(tentativas):
        try:
            obj = _json(llm(prompt))
            if validar:
                validar(obj)
            return obj
        except ValueError as exc:  # inclui SaidaTruncada (fabrica_llm) e RespostaInvalida
            ultimo_erro = exc
    raise RespostaInvalida(f"resposta inválida após {tentativas} tentativas: {ultimo_erro}")


def _mapear(fn, itens: list, trabalhadores: int = TRABALHADORES) -> list:
    """fn aplicado a cada item em paralelo, com o resultado na mesma ordem dos itens."""
    if trabalhadores <= 1 or len(itens) <= 1:
        return [fn(i) for i in itens]
    with ThreadPoolExecutor(max_workers=trabalhadores) as ex:
        return list(ex.map(fn, itens))


def preencher_marcadores(texto: str, gerador: GeradorPII) -> tuple[str, Counter, list[str]]:
    """Troca cada marcador por um valor fictício. Devolve (texto, contagem por tipo, nomes inseridos)."""
    contagem: Counter = Counter()
    nomes: list[str] = []

    def _troca(m: re.Match) -> str:
        tipo = m.group(1)
        valor = gerador.preencher(tipo)
        contagem[tipo] += 1
        if tipo == "NOME":
            nomes.append(valor)
        return valor

    return MARCADORES.sub(_troca, texto), contagem, nomes


def cabecalho(doc_id: str, titulo: str, tipo: str, especialidade: str) -> str:
    return (f"doc_id: {doc_id}\ntitulo: {titulo}\ntipo: {tipo}\nespecialidade: {especialidade}\n"
            f"versao: {VERSAO}\ndata: {DATA_DOC}\n\n")


def planejar_documentos() -> list[dict]:
    """Lista de documentos a gerar: protocolos, POPs, laudos e receitas do catálogo, cada um com tema próprio."""
    docs = [{"doc_id": p["doc_id"], "tipo": "protocolo", "especialidade": p["especialidade"],
             "titulo": p["titulo"]} for p in PROTOCOLOS]
    docs += [{"doc_id": d["doc_id"], "tipo": "pop", "especialidade": "rotina hospitalar", "titulo": d["titulo"]}
             for d in POPS]
    docs += [{"doc_id": d["doc_id"], "tipo": "laudo", "especialidade": "modelo", "titulo": d["titulo"]}
             for d in MODELOS_LAUDO]
    docs += [{"doc_id": d["doc_id"], "tipo": "receita", "especialidade": "modelo", "titulo": d["titulo"]}
             for d in MODELOS_RECEITA]
    return docs


def prompt_documento(doc: dict) -> str:
    tipo = doc["tipo"]
    instrucao = INSTRUCAO[tipo].format(titulo=doc["titulo"])
    marcadores = MARCADORES_TEXTO if tipo in ("laudo", "receita") else SEM_MARCADORES
    return PROMPT_DOCUMENTO.format(hospital=HOSPITAL, tipo=tipo, instrucao_tipo=instrucao,
                                   instrucao_marcadores=marcadores)


def _validar_documento(obj) -> None:
    if not isinstance(obj, dict) or not isinstance(obj.get("corpo"), str):
        raise RespostaInvalida("JSON sem o campo 'corpo'")
    corpo = obj["corpo"].strip()
    if len(corpo) < 300:
        raise RespostaInvalida(f"corpo curto demais ({len(corpo)} caracteres)")
    if _META_TEXTO.search(corpo):
        raise RespostaInvalida(f"corpo com texto de conversa do modelo: {_META_TEXTO.search(corpo).group(0)!r}")


def gerar_documentos(llm, gerador: GeradorPII, pasta: Path = RAW_DOCS) -> dict:
    """Gera os documentos que ainda não existem, com PII marcada. Grava .md (com PII) e .json (contagem e nomes).
    As chamadas ao LLM rodam em paralelo; o preenchimento da PII segue a ordem do catálogo (reprodutível)."""
    pasta.mkdir(parents=True, exist_ok=True)
    pendentes = [d for d in planejar_documentos() if not (pasta / f"{d['doc_id']}.md").exists()]
    resumo = {"documentos_existentes": len(planejar_documentos()) - len(pendentes), "gerados": 0,
              "falhas": 0, "pii_inserida": Counter()}

    def _gerar(doc):
        return _tentar(_chamar_json, llm, prompt_documento(doc), 3, _validar_documento)

    for doc, bruto in zip(pendentes, _mapear(_gerar, pendentes)):
        if isinstance(bruto, Exception):
            FALHAS.append(f"doc:{doc['doc_id']}: {str(bruto)[:160]}")
            resumo["falhas"] += 1
            continue
        corpo, contagem, nomes = preencher_marcadores(bruto["corpo"], gerador)
        (pasta / f"{doc['doc_id']}.md").write_text(
            cabecalho(doc["doc_id"], doc["titulo"], doc["tipo"], doc["especialidade"]) + corpo.strip() + "\n",
            encoding="utf-8")
        (pasta / f"{doc['doc_id']}.json").write_text(json.dumps(
            {"doc_id": doc["doc_id"], "tipo": doc["tipo"], "pii_inseridas": dict(contagem), "nomes": nomes},
            ensure_ascii=False, indent=2), encoding="utf-8")
        resumo["gerados"] += 1
        resumo["pii_inserida"] += contagem
    resumo["pii_inserida"] = dict(resumo["pii_inserida"])
    resumo["documentos"] = resumo["documentos_existentes"] + resumo["gerados"]
    return resumo


def hash_texto(texto: str) -> str:
    return hashlib.md5(texto.encode("utf-8")).hexdigest()[:12]


def _registro_qa(pares: list[dict], doc_id: str, tipo: str, fonte: str, trecho: str | None = None,
                 contexto: str | None = None, hash_doc: str | None = None) -> list[dict]:
    saida = []
    for i, p in enumerate(pares, 1):
        reg = {"id": f"{doc_id}-qa{i}", "tipo": tipo, "pergunta": p["pergunta"], "resposta": p["resposta"],
               "fonte": fonte, "doc_id": doc_id}
        if trecho:
            reg["trecho"] = trecho
        if contexto:
            reg["contexto_paciente"] = contexto
        if hash_doc:
            reg["hash_doc"] = hash_doc
        saida.append(reg)
    return saida


def _validar_pares(obj) -> None:
    if not isinstance(obj, list) or not obj:
        raise RespostaInvalida("esperava uma lista de pares")
    for p in obj:
        if not isinstance(p, dict) or not str(p.get("pergunta", "")).strip() or not str(p.get("resposta", "")).strip():
            raise RespostaInvalida("par sem pergunta ou resposta")


def gerar_qa_documentos(llm, docs_sinteticos: Path = SYN_DOCS, existentes: list[dict] | None = None) -> list[dict]:
    """Perguntas e respostas sobre cada documento já anonimizado (fonte = doc_id).
    Pares de `existentes` são mantidos quando o documento não mudou (mesmo hash_doc); os demais são gerados."""
    textos = {d["doc_id"]: (docs_sinteticos / f"{d['doc_id']}.md").read_text(encoding="utf-8")
              for d in planejar_documentos() if (docs_sinteticos / f"{d['doc_id']}.md").exists()}
    validos = {doc_id: hash_texto(t) for doc_id, t in textos.items()}
    mantidos = [r for r in (existentes or []) if r.get("tipo") == "documento"
                and r.get("hash_doc") and validos.get(r["doc_id"]) == r["hash_doc"]]
    feitos = {r["doc_id"] for r in mantidos}
    pendentes = [d for d in planejar_documentos() if d["doc_id"] in textos and d["doc_id"] not in feitos]

    def _gerar(doc):
        n = PERGUNTAS_POR_PROTOCOLO if doc["tipo"] == "protocolo" else PERGUNTAS_POR_OUTRO_DOC
        prompt = PROMPT_PERGUNTAS.format(hospital=HOSPITAL, n=n, doc_id=doc["doc_id"], texto=textos[doc["doc_id"]])
        return _tentar(_chamar_json, llm, prompt, 3, _validar_pares)

    novos = []
    for doc, pares in zip(pendentes, _mapear(_gerar, pendentes)):
        if isinstance(pares, Exception):
            FALHAS.append(f"qa:{doc['doc_id']}: {str(pares)[:160]}")
            continue
        texto = textos[doc["doc_id"]]
        novos += _registro_qa(pares, doc["doc_id"], "documento", doc["doc_id"], trecho=texto[:1000],
                              hash_doc=validos[doc["doc_id"]])
    ordem = {d["doc_id"]: i for i, d in enumerate(planejar_documentos())}
    return sorted(mantidos + novos, key=lambda r: (ordem.get(r["doc_id"], 999), r["id"]))


def coletar_contextos(quantidade: int = PACIENTES_CONTEXTUAIS, seed: int = SEED, db=None) -> list[dict]:
    """Contextos de pacientes sorteados do banco local. Usa só as consultas sem PII (formatar_contexto_paciente)."""
    from src.db.consultas import listar_exames_pendentes, exames_fora_da_faixa, obter_resumo_paciente
    from src.db.seed import conectar_db
    from src.chains.prompts import formatar_contexto_paciente
    conexao = db or conectar_db()
    ids = [r["id"] for r in conexao.execute("SELECT id FROM pacientes ORDER BY id")]
    escolhidos = random.Random(seed).sample(ids, min(quantidade, len(ids)))
    contextos = []
    for pid in escolhidos:
        resumo = obter_resumo_paciente(pid, db=conexao)
        pendentes = listar_exames_pendentes(pid, db=conexao)["exames"]
        fora = exames_fora_da_faixa(pid, db=conexao)
        texto = formatar_contexto_paciente(resumo, pendentes, fora["exames"], fora["anteriores"])
        contextos.append({"paciente_id": pid, "contexto": texto, "fonte_paciente": resumo["fonte"],
                          "comorbidades": resumo.get("comorbidades", [])})
    return contextos


def _protocolo_para(contexto: dict, rng: random.Random) -> dict:
    """Protocolo ligado à primeira comorbidade conhecida do paciente; sem correspondência, um protocolo sorteado."""
    for comorbidade in contexto.get("comorbidades") or []:
        doc_id = PROTOCOLO_POR_COMORBIDADE.get(comorbidade)
        if doc_id:
            return next(p for p in PROTOCOLOS if p["doc_id"] == doc_id)
    return rng.choice(PROTOCOLOS)


def gerar_qa_contextual(llm, contextos: list[dict], docs_sinteticos: Path = SYN_DOCS,
                        seed: int = SEED, existentes: list[dict] | None = None) -> list[dict]:
    """Uma pergunta por paciente, respondida com os dados do prontuário e um protocolo coerente com o paciente.
    Um par de `existentes` é mantido quando o paciente, o contexto e o trecho do protocolo são os mesmos."""
    rng = random.Random(seed)
    anteriores = {r["id"]: r for r in (existentes or []) if r.get("tipo") == "contextual"}
    planos, mantidos = [], {}
    for c in contextos:
        proto = _protocolo_para(c, rng)
        trecho = (docs_sinteticos / f"{proto['doc_id']}.md").read_text(encoding="utf-8")[:1000]
        antigo = anteriores.get(f"CTX-{c['paciente_id']}")
        if antigo and antigo.get("trecho") == trecho and antigo.get("contexto_paciente") == c["contexto"]:
            mantidos[c["paciente_id"]] = antigo
        else:
            planos.append((c, proto, trecho))

    def _validar_par(obj):
        if not isinstance(obj, dict) or not str(obj.get("pergunta", "")).strip() or not str(obj.get("resposta", "")).strip():
            raise RespostaInvalida("esperava {pergunta, resposta}")

    def _gerar(plano):
        c, proto, trecho = plano
        prompt = PROMPT_CONTEXTUAL.format(hospital=HOSPITAL, contexto=c["contexto"], doc_id=proto["doc_id"], trecho=trecho)
        return _tentar(_chamar_json, llm, prompt, 3, _validar_par)

    novos = {}
    for (c, proto, trecho), par in zip(planos, _mapear(_gerar, planos)):
        if isinstance(par, Exception):
            FALHAS.append(f"ctx:{c['paciente_id']}: {str(par)[:160]}")
            continue
        novos[c["paciente_id"]] = {"id": f"CTX-{c['paciente_id']}", "tipo": "contextual", "pergunta": par["pergunta"],
                                   "resposta": par["resposta"], "fonte": f"{proto['doc_id']}; {c['fonte_paciente']}",
                                   "doc_id": proto["doc_id"], "trecho": trecho, "contexto_paciente": c["contexto"]}
    return [mantidos.get(c["paciente_id"]) or novos[c["paciente_id"]] for c in contextos
            if c["paciente_id"] in mantidos or c["paciente_id"] in novos]


def _itens_traducao(bloco: list[dict]) -> str:
    return "\n\n".join(f"[id: {r['id']}]\nPERGUNTA: {r['pergunta']}\nRESPOSTA: {r['resposta']}" for r in bloco)


def _traduzir_bloco(llm, bloco: list[dict]) -> list[tuple[dict, dict]]:
    """Pares (original, tradução). Casa pelo id; sem ids na resposta, só aceita se a quantidade bater."""
    traduzidos = _chamar_json(llm, PROMPT_TRADUCAO.format(itens=_itens_traducao(bloco)), validar=_validar_pares)
    por_id = {str(t.get("id")): t for t in traduzidos if t.get("id")}
    if por_id and all(r["id"] in por_id for r in bloco):
        return [(r, por_id[r["id"]]) for r in bloco]
    if not por_id and len(traduzidos) == len(bloco):
        return list(zip(bloco, traduzidos))
    raise RespostaInvalida("tradução com ids ou quantidade diferentes do lote")


def traduzir_medquad(llm, origem: Path = MEDQUAD_SAIDA, lote: int = LOTE_MEDQUAD,
                     existentes: list[dict] | None = None) -> list[dict]:
    """Traduz os pares ainda não traduzidos. Lote que falha é refeito item a item, para não perder o lote inteiro."""
    linhas = [json.loads(l) for l in origem.read_text(encoding="utf-8").splitlines() if l.strip()]
    ids_origem = {r["id"] for r in linhas}
    feitos = {r["id"]: r for r in (existentes or []) if r.get("id") in ids_origem}
    pendentes = [r for r in linhas if r["id"] not in feitos]
    blocos = [pendentes[i:i + lote] for i in range(0, len(pendentes), lote)]

    def _bloco(bloco):
        resultado = _tentar(_traduzir_bloco, llm, bloco)
        if not isinstance(resultado, Exception):
            return resultado
        pares = []
        for r in bloco:
            item = _tentar(_traduzir_bloco, llm, [r])
            if isinstance(item, Exception):
                FALHAS.append(f"medquad:{r['id']}: {str(item)[:160]}")
            else:
                pares += item
        return pares

    novos = {}
    for pares in _mapear(_bloco, blocos):
        for r, t in pares:
            novos[r["id"]] = {**r, "pergunta": t["pergunta"], "resposta": t["resposta"], "idioma_origem": "en"}
    return [feitos.get(r["id"]) or novos[r["id"]] for r in linhas if r["id"] in feitos or r["id"] in novos]


class Orcamento:
    """Chama o modelo de geração e soma tokens e gasto estimado; para a execução ao atingir o teto."""

    def __init__(self, teto_usd: float, modelo=None):
        self.teto_usd = teto_usd
        self._modelo = modelo
        self._trava = threading.Lock()
        self.chamadas = self.tokens_entrada = self.tokens_saida = self.truncadas = 0
        self.gasto_usd = 0.0

    def _somar(self, uso: dict | None, truncada: bool = False) -> None:
        uso = uso or {}
        with self._trava:
            self.chamadas += 1
            self.truncadas += int(truncada)
            self.tokens_entrada += uso.get("input_tokens", 0)
            self.tokens_saida += uso.get("output_tokens", 0)
            self.gasto_usd = (self.tokens_entrada * PRECO_ENTRADA_USD_POR_M
                              + self.tokens_saida * PRECO_SAIDA_USD_POR_M) / 1e6

    def __call__(self, prompt: str) -> str:
        from src.llm.fabrica_llm import SaidaTruncada, get_llm
        if self.gasto_usd >= self.teto_usd:
            raise TetoAtingido(f"teto de US$ {self.teto_usd} atingido (gasto estimado US$ {self.gasto_usd:.2f})")
        if self._modelo is None:
            self._modelo = get_llm("geracao")
        try:
            msg = self._modelo.invoke(prompt)
        except SaidaTruncada as exc:
            self._somar(getattr(exc, "uso", None), truncada=True)
            raise
        self._somar(getattr(msg, "usage_metadata", None))
        return msg.content if isinstance(msg.content, str) else str(msg.content)

    def resumo(self) -> dict:
        return {"chamadas": self.chamadas, "saidas_truncadas": self.truncadas, "tokens_entrada": self.tokens_entrada,
                "tokens_saida": self.tokens_saida, "gasto_estimado_usd": round(self.gasto_usd, 4),
                "preco_referencia_usd_por_m": {"entrada": PRECO_ENTRADA_USD_POR_M, "saida": PRECO_SAIDA_USD_POR_M}}


def registrar_execucao(etapa: str, resultado: dict, orcamento: Orcamento, inicio: float,
                       destino: Path = RELATORIO_GERACAO) -> dict:
    """Acrescenta a execução em analise/relatorios/geracao.json: contagens, tokens, gasto e falhas com o motivo."""
    atual = json.loads(destino.read_text(encoding="utf-8")) if destino.exists() else {"execucoes": []}
    entrada = {"etapa": etapa, "modelo": config.CLAUDE_MODELO_RAPIDO, "data": datetime.now().isoformat(timespec="seconds"),
               "duracao_s": round(time.time() - inicio, 1), "resultado": resultado, **orcamento.resumo(),
               "falhas": len(FALHAS), "falhas_detalhe": list(FALHAS)}
    atual["execucoes"].append(entrada)
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text(json.dumps(atual, ensure_ascii=False, indent=2), encoding="utf-8")
    return entrada


def exportar_prompts(pasta: Path = PROMPTS_DIR) -> None:
    """Grava os prompts em uso em docs/dados/prompts_geracao/ (rastreabilidade do dataset)."""
    pasta.mkdir(parents=True, exist_ok=True)
    (pasta / "documento.md").write_text(f"# Prompt de geração de documento\n\n```\n{PROMPT_DOCUMENTO}\n```\n", encoding="utf-8")
    tipos = "\n\n".join(f"## {t}\n{instr}" for t, instr in INSTRUCAO.items())
    temas = "\n".join(f"- {d['doc_id']}: {d['titulo']}" for d in planejar_documentos())
    (pasta / "instrucoes_por_tipo.md").write_text(
        f"# Instruções por tipo de documento\n\n{tipos}\n\n## Marcadores (laudo e receita)\n{MARCADORES_TEXTO}\n\n"
        f"## Tema de cada documento\n{temas}\n", encoding="utf-8")
    (pasta / "perguntas_sobre_documento.md").write_text(
        f"# Prompt de perguntas sobre documento\n\n```\n{PROMPT_PERGUNTAS}\n```\n", encoding="utf-8")
    (pasta / "pergunta_contextual.md").write_text(
        f"# Prompt de pergunta com contexto de paciente\n\n```\n{PROMPT_CONTEXTUAL}\n```\n", encoding="utf-8")
    (pasta / "traducao_medquad.md").write_text(
        f"# Prompt de tradução do MedQuAD (lotes de {LOTE_MEDQUAD})\n\n```\n{PROMPT_TRADUCAO}\n```\n", encoding="utf-8")


def estimar_chamadas() -> dict:
    total_docs = len(planejar_documentos())
    return {
        "docs": total_docs,
        "qa_documentos": total_docs,
        "qa_contextual": PACIENTES_CONTEXTUAIS,
        "traducao_medquad_lotes": -(-400 // LOTE_MEDQUAD),
    }


def _confirmado(etapa: str, confirmar: bool) -> bool:
    print(f"Etapa '{etapa}' faz chamadas pagas ao Claude ({config.CLAUDE_MODELO_RAPIDO}). "
          f"Estimativa (máximo, sem retomada): {estimar_chamadas()}")
    if not confirmar:
        print("Nada foi chamado. Rode de novo com --confirmar depois de autorizar o gasto.")
    return confirmar


def _ler_jsonl(caminho: Path) -> list[dict]:
    if not caminho.exists():
        return []
    return [json.loads(l) for l in caminho.read_text(encoding="utf-8").splitlines() if l.strip()]


def _gravar_jsonl(registros: list[dict], destino: Path) -> None:
    destino.parent.mkdir(parents=True, exist_ok=True)
    with destino.open("w", encoding="utf-8") as f:
        for r in registros:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Geração sintética paga (Claude). Exige --confirmar.")
    parser.add_argument("etapa", choices=["docs", "qa", "medquad"])
    parser.add_argument("--confirmar", action="store_true")
    parser.add_argument("--teto-usd", type=float, default=5.0, help="teto de gasto estimado desta execução")
    args = parser.parse_args(argv)
    if not _confirmado(args.etapa, args.confirmar):
        return 0
    exportar_prompts()
    llm = Orcamento(args.teto_usd)
    inicio = time.time()
    FALHAS.clear()
    if args.etapa == "docs":
        resultado = gerar_documentos(llm, GeradorPII(SEED))
    elif args.etapa == "qa":
        existentes = _ler_jsonl(QA_BRUTAS)
        documentos = gerar_qa_documentos(llm, existentes=existentes)
        contextuais = gerar_qa_contextual(llm, coletar_contextos(), existentes=existentes)
        _gravar_jsonl(documentos + contextuais, QA_BRUTAS)
        resultado = {"pares_documento": len(documentos), "pares_contextuais": len(contextuais),
                     "documentos_com_pares": len({r["doc_id"] for r in documentos})}
    else:
        registros = traduzir_medquad(llm, existentes=_ler_jsonl(MEDQUAD_PT))
        _gravar_jsonl(registros, MEDQUAD_PT)
        resultado = {"pares_traduzidos": len(registros)}
    entrada = registrar_execucao(args.etapa, resultado, llm, inicio)
    print(json.dumps({k: v for k, v in entrada.items() if k != "falhas_detalhe"}, ensure_ascii=False, indent=2))
    for f in FALHAS[:20]:
        print("  falha:", f)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
