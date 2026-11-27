# O QUE: gera os PNG dos dois grafos LangGraph (Fluxo A e Fluxo B) em docs/diagramas/langgraph/.
# POR QUE: o desenho em texto (draw_ascii) não serve para o relatório. O draw_png do LangGraph exige o Graphviz
#          instalado no sistema, e o mermaid.ink exige rede; este script só usa matplotlib e os nós e arestas do
#          próprio grafo, então roda offline e sem custo.
# ABORDAGEM: layout em camadas. A profundidade de cada nó é a distância mínima desde o nó de entrada; os nós
#            de uma mesma camada ficam lado a lado. Arestas condicionais saem tracejadas, com o rótulo da aresta.
# IMPACTO: docs/diagramas/langgraph/fluxo_a_assistente.png e fluxo_b_atendimento.png.
#
# Uso: python scripts/desenhar_grafos.py

from collections import defaultdict, deque
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

import config  # noqa: E402
from src.grafos import grafo_assistente as A  # noqa: E402
from src.grafos import grafo_atendimento as B  # noqa: E402

DESTINO = config.RAIZ / "docs" / "diagramas" / "langgraph"
NOS_TERMINAIS = {"__start__", "__end__"}


def _camadas(nos: list[str], arestas: list[tuple[str, str]], origem: str) -> dict[str, int]:
    prox = defaultdict(list)
    for a, b in arestas:
        prox[a].append(b)
    prof = {origem: 0}
    fila = deque([origem])
    while fila:
        n = fila.popleft()
        for m in prox[n]:
            if m not in prof:
                prof[m] = prof[n] + 1
                fila.append(m)
    for n in nos:  # nó sem caminho desde a entrada (não deve existir): fica na última camada
        prof.setdefault(n, max(prof.values()) + 1)
    return prof


def desenhar(grafo, titulo: str, arquivo: Path) -> None:
    g = grafo.get_graph()
    nos = [n for n in g.nodes if n not in NOS_TERMINAIS]
    arestas = [(e.source, e.target) for e in g.edges]
    entrada = next(e.target for e in g.edges if e.source == "__start__")
    prof = _camadas(nos, [a for a in arestas if a[0] not in NOS_TERMINAIS and a[1] not in NOS_TERMINAIS], entrada)
    camadas = defaultdict(list)
    for n in nos:
        camadas[prof[n]].append(n)
    largura_max = max(len(v) for v in camadas.values())
    caixa_w, caixa_h = 2.6, 0.7
    pos = {}
    for c, lista in camadas.items():
        for i, n in enumerate(lista):
            x = (i - (len(lista) - 1) / 2) * (caixa_w + 0.6)
            pos[n] = (x, -c * 1.6)
    fig_w = max(8, largura_max * (caixa_w + 0.6) + 1)
    fig_h = (len(camadas) + 1) * 1.6 + 1
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    for origem_no, destino_no in arestas:
        if origem_no == "__start__":
            x0, y0 = 0, 1.2
        elif origem_no not in pos:
            continue
        else:
            x0, y0 = pos[origem_no]
        if destino_no == "__end__":
            continue
        x1, y1 = pos[destino_no]
        condicional = len([1 for a, _ in arestas if a == origem_no]) > 1
        # Âncoras na borda das caixas: topo/base quando o destino está em outra camada; laterais quando estão
        # na mesma camada. Setas de volta (destino acima da origem) curvam para o lado.
        if abs(y1 - y0) > 1e-6:
            sa = (x0, y0 - caixa_h / 2) if y1 < y0 else (x0, y0 + caixa_h / 2)
            sb = (x1, y1 + caixa_h / 2) if y1 < y0 else (x1, y1 - caixa_h / 2)
        else:
            lado = 1 if x1 > x0 else -1
            sa = (x0 + lado * caixa_w / 2, y0)
            sb = (x1 - lado * caixa_w / 2, y1)
        volta = y1 > y0
        salto = abs(round((y1 - y0) / 1.6))
        rad = (0.45 if salto > 1 else 0.2) if volta else 0.04  # volta longa passa ao lado das caixas
        ax.annotate("", xy=sb, xytext=sa, zorder=1,
                    arrowprops=dict(arrowstyle="-|>", lw=1, color="#555",
                                    linestyle="--" if condicional else "-",
                                    connectionstyle=f"arc3,rad={rad}"))
    if "__start__" in [e.source for e in g.edges]:
        ax.text(0, 1.45, "início", ha="center", fontsize=9, color="#555")
    for n, (x, y) in pos.items():
        cor = "#dbeafe"
        if n in ("revisao_humana",):
            cor = "#fde68a"
        elif n in ("recusar", "bloqueado"):
            cor = "#fecaca"
        elif n in ("guardrail_entrada", "guardrail_saida", "guardrail_saida_atendimento"):
            cor = "#d1fae5"
        ax.add_patch(FancyBboxPatch((x - caixa_w / 2, y - caixa_h / 2), caixa_w, caixa_h,
                                    boxstyle="round,pad=0.02", fc=cor, ec="#334155", lw=1, zorder=2))
        ax.text(x, y, n, ha="center", va="center", fontsize=9, zorder=3)
    ax.set_title(titulo, fontsize=12)
    ax.set_xlim(-fig_w / 2, fig_w / 2)
    ax.set_ylim(-(len(camadas)) * 1.6 - 0.8, 1.9)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(arquivo, dpi=150)
    plt.close(fig)
    print(f"{arquivo.name}: {len(nos)} nós, {len(arestas)} arestas")


if __name__ == "__main__":
    DESTINO.mkdir(parents=True, exist_ok=True)
    desenhar(A.criar_grafo_assistente(), "Fluxo A: assistente do médico", DESTINO / "fluxo_a_assistente.png")
    desenhar(B.criar_grafo_atendimento(), "Fluxo B: atendimento automatizado", DESTINO / "fluxo_b_atendimento.png")
