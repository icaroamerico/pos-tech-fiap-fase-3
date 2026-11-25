# O QUE: imprime a linha do tempo de um trace do audit.jsonl (nós em ordem, tempo, modelo,
#        tokens, fontes, guardrails, decisão humana e resumo).
# POR QUE: R7 + item "logs e validação das respostas" do vídeo: mostrar o rastreamento de
#          uma pergunta de forma legível.
# ABORDAGEM: leitura do JSONL gerado por src/observabilidade/auditoria.py; sem dependências.
# IMPACTO: usado no roteiro de demo (Fase 12) e para depurar os grafos.
#
# Uso: python -m src.observabilidade.ver_trace [trace_id]      (sem argumento: último trace)

import sys

from src.observabilidade.auditoria import ler_eventos


def formatar(eventos: list[dict]) -> str:
    if not eventos:
        return "Nenhum trace encontrado."
    linhas = []
    # Ordena pela ordem de início do nó: um nó que chama um subgrafo (agente_clinico) termina depois
    # dos nós internos e seria impresso fora de lugar se seguisse a ordem do arquivo.
    eventos = sorted(eventos, key=lambda e: ({"inicio": 0, "no": 1}.get(e["evento"], 2), e.get("ordem", 0)))
    for e in eventos:
        if e["evento"] == "inicio":
            linhas.append(f"TRACE {e['trace_id']} | fluxo={e['fluxo']} | origem={e['origem_input']} | "
                          f"usuário={e['usuario_id']} ({e['papel']}) | paciente={e['paciente_id']}")
            if e.get("pergunta"):
                linhas.append(f"  pergunta: {e['pergunta']}")
        elif e["evento"] == "no":
            tok = f"{e['tokens_in']}→{e['tokens_out']} tok" if e.get("tokens_in") is not None else "-"
            linhas.append(f"  {e['ordem']:>2}. {e['no']:<22} {e['status']:<8} {e['latencia_ms']:>9.1f} ms  "
                          f"modelo={e.get('modelo') or '-'}  {tok}")
            if e.get("fontes"):
                linhas.append(f"      fontes: {', '.join(e['fontes'])}")
            for v in e.get("guardrails") or []:
                linhas.append(f"      guardrail {v['regra']}: {v['detalhe']}")
            if e.get("decisao_humana"):
                linhas.append(f"      decisão humana: {e['decisao_humana']}")
            if e.get("erro"):
                linhas.append(f"      ERRO: {e['erro']}")
        elif e["evento"] == "resumo":
            linhas.append(f"RESUMO: {e['status']} | {e['tempo_total_ms']:.0f} ms | tokens {e['tokens_in']}→{e['tokens_out']} "
                          f"(total {e['tokens_total']}) | modelos {e['modelos']}")
            linhas.append(f"  caminho: {' → '.join(e['caminho'])}")
            linhas.append(f"  fontes: {e['fontes']} | guardrails: {e['violacoes_guardrail']} | decisão: {e['decisao_humana']}")
    return "\n".join(linhas)


if __name__ == "__main__":
    print(formatar(ler_eventos(sys.argv[1] if len(sys.argv) > 1 else None)))
