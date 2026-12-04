# O QUE: roda perguntas fixas dos dois fluxos com os modelos reais e salva os traces em uma pasta de exemplos.
# POR QUE: os exemplos de analise/logs/exemplos/ mostram o caminho de cada pergunta no grafo, as fontes, os
#          guardrails acionados e a revisão humana, com o Claude e o modelo fine-tuned de verdade.
# ABORDAGEM: três perguntas do Fluxo A (protocolo, paciente, conduta), uma conduta sem paciente e o atendimento 12
#            do Fluxo B. A revisão humana é aprovada pelo próprio script (revisor_id=1), sem leitura do rascunho:
#            as condutas gravadas no banco não são revisões reais (rode src.db.seed depois para limpar).
# IMPACTO: fluxo_a_*.jsonl, fluxo_b_atendimento_12.jsonl e resumo_traces.json na pasta indicada.
#
# Uso: LLM_MODO=real python scripts/traces_reais.py analise/logs/exemplos
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.getcwd())
import config
from src.db.consultas import obter_usuario
from src.grafos import grafo_assistente, grafo_atendimento
from src.observabilidade.auditoria import ler_eventos
from src.observabilidade.ver_trace import formatar

assert config.LLM_MODO == "real", "rode com LLM_MODO=real"
config.validate_environment()
destino = Path(sys.argv[1])
destino.mkdir(parents=True, exist_ok=True)
medico = obter_usuario(1)

casos = [
    ("protocolo", "Qual o protocolo para dor torácica?"),
    ("paciente", "Quais exames estão pendentes ou alterados do paciente 12?"),
    ("conduta", "Qual conduta sugerir para o paciente 12, considerando os exames atuais?"),
    ("conduta_sem_paciente", "Qual a conduta inicial para dor torácica com suspeita de síndrome coronariana aguda?"),
]
resumo = []
app = grafo_assistente.criar_grafo_assistente()
for nome, pergunta in casos:
    thread = grafo_assistente.novo_thread(medico["id"])
    estado = grafo_assistente.perguntar(app, pergunta, usuario=medico, thread_id=thread)
    pausou = bool(estado.get("pausado"))
    rascunho = estado.get("resposta_rascunho")
    if pausou:
        estado = grafo_assistente.decidir(app, thread_id=thread, acao="aprovar", revisor_id=medico["id"])
    trace = estado.get("trace_id")
    eventos = ler_eventos(trace)
    (destino / f"fluxo_a_{nome}.jsonl").write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in eventos),
                                                    encoding="utf-8")
    resumo.append({"caso": nome, "pergunta": pergunta, "trace_id": trace, "pausou_para_revisao": pausou,
                   "intencao": estado.get("intencao"), "fontes": estado.get("sources"),
                   "regras": [v["regra"] for v in estado.get("violacoes_guardrail") or [] if not v.get("ok", True)],
                   "rascunho": rascunho, "resposta_final": estado.get("resposta_final"), "etapa": estado.get("etapa_atual")})
    print(f"\n===== FLUXO A / {nome}: {pergunta}\n{formatar(eventos)}\n--- resposta final ---\n{estado.get('resposta_final')}")

app_b = grafo_atendimento.criar_grafo_atendimento()
estado = grafo_atendimento.iniciar_atendimento(app_b, 12, usuario=medico)
pausou = bool(estado.get("pausado"))
rascunho = estado.get("resposta_rascunho")
if pausou:
    estado = grafo_atendimento.decidir(app_b, thread_id=estado["thread_id"], acao="aprovar", revisor_id=medico["id"])
eventos = ler_eventos(estado.get("trace_id"))
(destino / "fluxo_b_atendimento_12.jsonl").write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in eventos),
                                                      encoding="utf-8")
resumo.append({"caso": "atendimento_12", "trace_id": estado.get("trace_id"), "pausou_para_revisao": pausou,
               "exames_pendentes": [e["tipo"] for e in estado.get("exames_pendentes") or []],
               "exames_alterados": [e["tipo"] for e in estado.get("exames_alterados") or []],
               "alertas": len(estado.get("alertas") or []), "fontes": estado.get("sources"),
               "regras": [v["regra"] for v in estado.get("violacoes_guardrail") or [] if not v.get("ok", True)],
               "rascunho": rascunho, "resposta_final": estado.get("resposta_final"), "etapa": estado.get("etapa_atual")})
print(f"\n===== FLUXO B / atendimento 12\n{formatar(eventos)}\n--- resposta final ---\n{estado.get('resposta_final')}")
(destino / "resumo_traces.json").write_text(json.dumps(resumo, ensure_ascii=False, indent=2), encoding="utf-8")
