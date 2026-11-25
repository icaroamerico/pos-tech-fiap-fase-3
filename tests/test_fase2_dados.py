import json
import random
import re

import pytest

from src.chains.prompts import PROMPT_GERACAO, SEM_PACIENTE, SYSTEM_PROMPT_ASSISTENTE
from src.data_prep import gerar_sinteticos as gs
from src.data_prep.anonimizacao import anonimizar, contar_pii
from src.data_prep.curadoria import curar, garantir_fonte, trocar_termos_proibidos
from src.data_prep.montar_dataset import dividir, montar, montar_exemplo
from src.data_prep.pii_falsa import GeradorPII
from src.data_prep.preprocessamento import limpar_texto


# --- pré-processamento ---

def test_limpar_texto_remove_html_e_controle():
    bruto = "<p>Dose  de <b>losartana</b></p>\r\n\r\n\r\n\x07fim"
    assert limpar_texto(bruto) == "Dose de losartana\n\nfim"


def test_limpar_texto_padroniza_unidades():
    assert limpar_texto("Glicose 99 mg/dl e troponina 0.04 ng/ml") == "Glicose 99 mg/dL e troponina 0.04 ng/mL"


def test_limpar_texto_idempotente():
    x = "<div>Pressão  120/80 mmHg\n\n\n\nGlicemia 90 mg/dl</div>"
    assert limpar_texto(limpar_texto(x)) == limpar_texto(x)


# --- curadoria ---

def test_trocar_termos_proibidos_cobre_variacoes():
    texto = "O Diagnóstico é X. Diagnósticos múltiplos. Diagnosticar cedo. Paciente diagnosticado. Diagnostico final."
    saida = trocar_termos_proibidos(texto)
    assert not re.search(r"diagn", saida, re.I)
    assert "Hipótese clínica é X" in saida
    assert "avaliado clinicamente" in saida


def test_garantir_fonte_uma_linha_no_fim():
    saida = garantir_fonte("Resposta.\nFonte: velha", "PROT-CARD-001")
    assert saida == "Resposta.\nFonte: PROT-CARD-001"


def _reg(i, resposta, pergunta="Qual a conduta para dor torácica?", fonte="PROT-CARD-001", tipo="documento"):
    return {"id": f"r{i}", "tipo": tipo, "pergunta": pergunta, "resposta": resposta, "fonte": fonte, "doc_id": fonte}


BOA = ("A conduta inicial inclui ECG seriado, dosagem de troponina e avaliação de risco conforme o protocolo "
       "interno do hospital para síndrome coronariana aguda.")


def test_curar_descarta_e_registra_motivos():
    registros = [
        _reg(1, BOA),
        _reg(2, ""),                                    # vazia
        _reg(3, "curta demais."),                       # curta
        _reg(4, BOA, fonte=""),                         # sem fonte
        _reg(5, BOA),                                   # duplicada da 1
        _reg(6, "Diagnóstico " + " ".join(["palavra"] * 500)),  # longa
        _reg(7, BOA.replace("troponina", "troponina diagnosticada")),  # aceita: termo vira "avaliada"
    ]
    aprovados, rel = curar(registros)
    motivos = rel["removidos_por_motivo"]
    assert motivos["resposta_vazia"] == 1
    assert motivos["muito_curta"] == 1
    assert motivos["sem_fonte"] == 1
    assert motivos["duplicada"] == 1
    assert motivos["muito_longa"] == 1
    assert rel["entrada"] == 7 and rel["saida"] == len(aprovados) == 2
    assert aprovados[-1]["resposta"].endswith("Fonte: PROT-CARD-001")
    assert "avaliada" in aprovados[-1]["resposta"]


def test_curar_remove_pergunta_igual_resposta():
    aprovados, rel = curar([_reg(1, BOA, pergunta=BOA)])
    assert aprovados == [] and rel["removidos_por_motivo"]["pergunta_igual_resposta"] == 1


# --- montagem do dataset ---

def _exemplos(n, tipo="documento"):
    return [{**_reg(i, BOA + f" Item {i}.", fonte="PROT-CARD-001", tipo=tipo),
             "resposta": garantir_fonte(BOA + f" Item {i}.", "PROT-CARD-001"),
             "trecho": "Protocolo de dor torácica com ECG e troponina.", "doc_id": "PROT-CARD-001"}
            for i in range(n)]


def test_montar_exemplo_system_igual_inferencia_e_fonte_final():
    ex = montar_exemplo(_exemplos(1)[0], random.Random(0))
    assert ex["messages"][0] == {"role": "system", "content": SYSTEM_PROMPT_ASSISTENTE}
    assert ex["messages"][-1]["content"].splitlines()[-1].startswith("Fonte:")


def test_montar_contextual_usa_formato_do_prompt_de_geracao():
    reg = _reg(9, garantir_fonte(BOA, "PROT-CARD-001"), tipo="contextual")
    reg.update({"contexto_paciente": "Paciente: [PACIENTE] (registro 2), 67 anos, sexo M",
                "trecho": "Trecho do protocolo.", "doc_id": "PROT-CARD-001"})
    ex = montar_exemplo(reg, random.Random(0))
    assert ex["com_contexto"] is True
    esperado = PROMPT_GERACAO.format_messages(contexto_paciente=reg["contexto_paciente"],
                                              contexto_rag="[Trecho 1] (doc_id: PROT-CARD-001)\nTrecho do protocolo.",
                                              pergunta=reg["pergunta"])[1].content
    assert ex["messages"][1]["content"] == esperado


def test_montar_proporcao_de_contexto_proxima_de_30_por_cento():
    exemplos = _exemplos(400)
    marcados = [montar_exemplo(e, random.Random(i)) for i, e in enumerate(exemplos)]
    frac = sum(m["com_contexto"] for m in marcados) / len(marcados)
    assert 0.2 < frac < 0.4


def test_split_80_10_10_disjunto_e_sem_diagn_nas_respostas(tmp_path):
    exemplos = _exemplos(100) + [{**e, "id": e["id"] + "-b", "tipo": "faq"} for e in _exemplos(50)]
    resumo = montar(
        [{**e, "resposta": e["resposta"]} for e in exemplos],
        pasta=tmp_path / "proc", amostras=tmp_path / "amostras",
    )
    ids = {}
    for nome in ("train", "val", "test"):
        linhas = [json.loads(l) for l in (tmp_path / "proc" / f"{nome}.jsonl").read_text().splitlines()]
        ids[nome] = {l["id"] for l in linhas}
        for l in linhas:
            assert not re.search(r"diagn", l["messages"][-1]["content"], re.I)
            assert l["messages"][-1]["content"].splitlines()[-1].startswith("Fonte:")
    assert ids["train"].isdisjoint(ids["val"]) and ids["train"].isdisjoint(ids["test"])
    total = sum(resumo[n]["exemplos"] for n in ("train", "val", "test"))
    assert total == 150
    assert abs(resumo["test"]["exemplos"] - 15) <= 2 and abs(resumo["val"]["exemplos"] - 15) <= 2
    assert (tmp_path / "amostras" / "amostra_treino.jsonl").exists()


# --- geração (LLM falso; nenhuma chamada paga) ---

def test_preencher_marcadores_conta_exato():
    texto = "Paciente {NOME}, CPF {CPF}, tel {TELEFONE} e {CPF}."
    saida, contagem, nomes = gs.preencher_marcadores(texto, GeradorPII(7))
    assert "{" not in saida
    assert contagem == {"NOME": 1, "CPF": 2, "TELEFONE": 1}
    assert len(nomes) == 1


def test_anonimizacao_zera_pii_gerada(tmp_path):
    gerador = GeradorPII(11)
    texto = ("Paciente {NOME}, CPF {CPF}, RG {RG}, telefone {TELEFONE}, e-mail {EMAIL}, "
             "CEP {CEP}, endereço {ENDERECO}, SUS {CARTAO_SUS}.")
    for _ in range(30):
        bruto, contagem, nomes = gs.preencher_marcadores(texto, gerador)
        antes = contar_pii(bruto, nomes)
        assert sum(antes.values()) > 0
        depois = contar_pii(anonimizar(bruto, nomes), nomes)
        assert sum(depois.values()) == 0, (bruto, anonimizar(bruto, nomes))


CORPO_LONGO = "Texto técnico do documento interno, com passos e critérios. " * 8


def test_gerar_documentos_com_llm_falso(tmp_path):
    def llm_falso(prompt):
        marcadores = "{NOME} {CPF} {TELEFONE}" if "Tipo: laudo" in prompt or "Tipo: receita" in prompt else ""
        return json.dumps({"titulo": "Título falso", "corpo": f"{CORPO_LONGO} {marcadores}"})

    resumo = gs.gerar_documentos(llm_falso, GeradorPII(3), pasta=tmp_path)
    assert resumo["documentos"] == len(gs.planejar_documentos()) == 98
    meta = json.loads((tmp_path / "LAUDO-001.json").read_text())
    assert meta["pii_inseridas"]["NOME"] == 1 and meta["pii_inseridas"]["CPF"] == 1
    assert len(meta["nomes"]) == 1
    texto = (tmp_path / "PROT-CARD-001.md").read_text()
    assert texto.startswith("doc_id: PROT-CARD-001") and "{" not in texto


def test_gerar_qa_documentos_e_contextual_com_llm_falso(tmp_path):
    for doc in gs.planejar_documentos():
        (tmp_path / f"{doc['doc_id']}.md").write_text(f"doc_id: {doc['doc_id']}\n\nTexto {doc['doc_id']}.")

    def llm_falso(prompt):
        if "perguntas que um médico" in prompt:
            return json.dumps([{"pergunta": "P?", "resposta": "Resposta curta de teste."}] * 2)
        return json.dumps({"pergunta": "Pergunta com paciente?", "resposta": "Resposta do contexto."})

    qa = gs.gerar_qa_documentos(llm_falso, docs_sinteticos=tmp_path)
    assert len(qa) == 2 * len(gs.planejar_documentos())  # llm_falso devolve 2 pares por documento
    contextos = [{"paciente_id": 2, "contexto": "Paciente: [PACIENTE]", "fonte_paciente": "prontuario:pacientes#2"}]
    ctx = gs.gerar_qa_contextual(llm_falso, contextos, docs_sinteticos=tmp_path)
    assert ctx[0]["tipo"] == "contextual" and ctx[0]["fonte"].endswith("prontuario:pacientes#2")
    assert ctx[0]["contexto_paciente"] == "Paciente: [PACIENTE]"


def test_traduzir_medquad_em_lotes(tmp_path):
    origem = tmp_path / "en.jsonl"
    origem.write_text("".join(json.dumps({"id": str(i), "pergunta": f"q{i}", "resposta": f"a{i}", "fonte": "u"}) + "\n"
                              for i in range(7)))
    chamadas = []

    def llm_falso(prompt):
        chamadas.append(prompt)
        n = prompt.count("PERGUNTA:")
        return json.dumps([{"pergunta": f"pt{k}", "resposta": f"ptr{k}"} for k in range(n)])

    saida = gs.traduzir_medquad(llm_falso, origem=origem, lote=5)
    assert len(chamadas) == 2 and len(saida) == 7
    assert saida[0]["idioma_origem"] == "en" and saida[0]["fonte"] == "u"


def test_gerador_pago_sem_confirmacao_nao_chama_llm(monkeypatch, capsys):
    import src.llm.fabrica_llm as fabrica

    def proibido(papel):
        raise AssertionError("não deveria chamar o LLM")

    monkeypatch.setattr(fabrica, "get_llm", proibido)
    assert gs.main(["docs"]) == 0
    assert "Nada foi chamado" in capsys.readouterr().out


def test_json_com_cercas_markdown():
    assert gs._json("```json\n[{\"a\": 1}]\n```") == [{"a": 1}]


def test_json_ignora_texto_depois_do_objeto():
    resposta = '```json\n{"titulo": "T", "corpo": "C"}\n```\n\nGerei o documento no formato pedido. Posso ajustar.'
    assert gs._json(resposta) == {"titulo": "T", "corpo": "C"}


def test_gerar_documentos_rejeita_resposta_sem_json(tmp_path):
    """Markdown sem JSON não vira documento: antes, a resposta inteira (com conversa do modelo) era gravada."""
    gs.FALHAS.clear()
    resumo = gs.gerar_documentos(lambda p: "**Documento em markdown** sem JSON {NOME}", GeradorPII(5), pasta=tmp_path)
    assert resumo["gerados"] == 0 and resumo["falhas"] == 98
    assert not (tmp_path / "POP-001.md").exists()
    assert len(gs.FALHAS) == 98


def test_validar_documento_recusa_conversa_do_modelo():
    with pytest.raises(gs.RespostaInvalida):
        gs._validar_documento({"corpo": CORPO_LONGO + "\n\nPosso convertê-lo para JSON se precisar."})
    gs._validar_documento({"corpo": CORPO_LONGO})


def test_cada_documento_tem_tema_proprio():
    """Prompts iguais geravam documentos iguais: todo documento planejado precisa de um título distinto."""
    docs = gs.planejar_documentos()
    assert len({d["titulo"] for d in docs}) == len(docs) == 98
    assert len({gs.prompt_documento(d) for d in docs}) == len(docs)


def test_traducao_casa_pelo_id_mesmo_fora_de_ordem(tmp_path):
    origem = tmp_path / "en.jsonl"
    origem.write_text("".join(json.dumps({"id": f"m{i}", "pergunta": f"q{i}", "resposta": f"a{i}", "fonte": f"u{i}"}) + "\n"
                              for i in range(3)))

    def llm_invertido(prompt):
        ids = re.findall(r"\[id: (m\d)\]", prompt)
        return json.dumps([{"id": i, "pergunta": f"pt-{i}", "resposta": f"ptr-{i}"} for i in reversed(ids)])

    saida = gs.traduzir_medquad(llm_invertido, origem=origem, lote=5)
    assert [(r["id"], r["pergunta"], r["fonte"]) for r in saida] == [("m0", "pt-m0", "u0"), ("m1", "pt-m1", "u1"),
                                                                       ("m2", "pt-m2", "u2")]


def test_traducao_retoma_sem_pagar_de_novo(tmp_path):
    origem = tmp_path / "en.jsonl"
    origem.write_text("".join(json.dumps({"id": f"m{i}", "pergunta": f"q{i}", "resposta": f"a{i}", "fonte": "u"}) + "\n"
                              for i in range(4)))
    ja_feitos = [{"id": "m0", "pergunta": "pt0", "resposta": "ptr0", "fonte": "u", "idioma_origem": "en"}]
    chamadas = []

    def llm_falso(prompt):
        ids = re.findall(r"\[id: (m\d)\]", prompt)
        chamadas.append(ids)
        return json.dumps([{"id": i, "pergunta": f"pt-{i}", "resposta": f"ptr-{i}"} for i in ids])

    saida = gs.traduzir_medquad(llm_falso, origem=origem, lote=5, existentes=ja_feitos)
    assert chamadas == [["m1", "m2", "m3"]]
    assert [r["id"] for r in saida] == ["m0", "m1", "m2", "m3"] and saida[0]["pergunta"] == "pt0"


def test_contextual_retoma_sem_pagar_de_novo(tmp_path):
    for doc in gs.planejar_documentos():
        (tmp_path / f"{doc['doc_id']}.md").write_text(f"doc_id: {doc['doc_id']}\n\nTexto {doc['doc_id']}.")
    contextos = [{"paciente_id": i, "contexto": f"Paciente {i}", "fonte_paciente": f"prontuario:pacientes#{i}",
                  "comorbidades": ["asma"]} for i in (1, 2)]
    chamadas = []

    def llm_falso(prompt):
        chamadas.append(prompt)
        return json.dumps({"pergunta": "Pergunta?", "resposta": "Resposta do contexto."})

    primeira = gs.gerar_qa_contextual(llm_falso, contextos, docs_sinteticos=tmp_path)
    assert len(chamadas) == 2 and all(r["doc_id"] == "PROT-PNEU-001" for r in primeira)
    segunda = gs.gerar_qa_contextual(llm_falso, contextos, docs_sinteticos=tmp_path, existentes=primeira)
    assert len(chamadas) == 2 and segunda == primeira


def test_saida_cortada_no_limite_vira_excecao():
    from langchain_core.outputs import ChatGeneration, ChatResult
    from langchain_core.messages import AIMessage
    from src.llm.fabrica_llm import SaidaTruncada, _so_texto

    cortada = ChatResult(generations=[ChatGeneration(message=AIMessage(
        content=[{"type": "text", "text": '{"corpo": "pela met'}], response_metadata={"stop_reason": "max_tokens"},
        usage_metadata={"input_tokens": 10, "output_tokens": 512, "total_tokens": 522}))])
    with pytest.raises(SaidaTruncada):
        _so_texto(cortada)
    completa = ChatResult(generations=[ChatGeneration(message=AIMessage(
        content=[{"type": "thinking", "thinking": "..."}, {"type": "text", "text": "ok"}],
        response_metadata={"stop_reason": "end_turn"}))])
    assert _so_texto(completa).generations[0].message.content == "ok"
