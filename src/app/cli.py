# O QUE: interface de linha de comando do assistente: login simulado, chat com o Fluxo A,
#        atendimento automatizado (Fluxo B) e desenho dos dois grafos.
# POR QUE: é a interface da demo. Quando um grafo para na revisão humana, a CLI mostra o rascunho,
#          as fontes e as regras que agiram, e pergunta [A]provar / [E]ditar / [R]ejeitar.
# ABORDAGEM: argparse com três modos. A entrada do usuário vem de uma função injetável (input por
#            padrão), o que permite testar uma sessão inteira com respostas roteirizadas.
#            Em LLM_MODO=real valida o ambiente (chave e Ollama do EC2) antes de começar.
# IMPACTO: comandos usados no roteiro de demo (Fase 12).
#
# Uso (a partir da raiz do repositório):
#   python -m src.app.cli [--usuario ID]                  chat com o assistente (Fluxo A)
#   python -m src.app.cli atendimento 12 [--usuario ID]   atendimento automatizado (Fluxo B)
#   python -m src.app.cli grafos                          desenho ASCII dos dois grafos
# Comandos no chat: /trace (linha do tempo da última pergunta), /historico, /novo (nova conversa), sair.

import argparse
import sys
from collections.abc import Callable

import config
from src.db.consultas import obter_usuario
from src.db.seed import conectar_db
from src.grafos import grafo_assistente, grafo_atendimento
from src.observabilidade.auditoria import ler_eventos
from src.observabilidade.ver_trace import formatar

Entrada = Callable[[str], str]
SAIR = {"sair", "exit", "quit", ":q"}


def preparar_ambiente(precisa_indice: bool) -> list[str]:
    """Erros que impedem rodar (lista vazia = ok). Avisos vão direto para a tela."""
    erros = []
    if config.LLM_MODO == "real":
        try:
            config.validate_environment()
        except EnvironmentError as exc:
            erros.append(str(exc))
    else:
        print("[modo fake] respostas roteirizadas, sem Ollama e sem Claude (LLM_MODO=fake).")
    if not config.DB_PATH.exists():
        erros.append(f"Banco não encontrado em {config.DB_PATH}. Rode: python -m src.db.seed")
    if precisa_indice and not config.VECTORSTORE_PATH.exists():
        print(f"[aviso] índice FAISS ausente em {config.VECTORSTORE_PATH}: perguntas de protocolo vão falhar. "
              "Rode: python -m src.rag.indexar  (para testar offline: python -m src.rag.indexar tests/fixtures/documentos)")
    return erros


def escolher_usuario(usuario_id: int | None, entrada: Entrada) -> dict | None:
    if usuario_id is None:
        con = conectar_db()
        print("Usuários:")
        for u in con.execute("SELECT id, nome, papel FROM usuarios ORDER BY id"):
            print(f"  {u['id']}. {u['nome']} ({u['papel']})")
        con.close()
        try:
            usuario_id = int(entrada("Entrar como (id): ").strip())
        except ValueError:
            return None
    return obter_usuario(usuario_id)


def _violacoes(estado: dict) -> list[dict]:
    return [v for v in estado.get("violacoes_guardrail") or [] if not v.get("ok", True)]


def _ler_texto(entrada: Entrada) -> str:
    print("Digite o texto final (linha vazia encerra):")
    linhas = []
    while (linha := entrada("")) != "":
        linhas.append(linha)
    return "\n".join(linhas)


def revisar(estado: dict, usuario: dict, entrada: Entrada, decidir: Callable[..., dict]) -> dict:
    """Laço de revisão humana: mostra o rascunho e repete até uma decisão válida."""
    while estado.get("pausado"):
        print("\n=== REVISÃO HUMANA OBRIGATÓRIA ===")
        print(estado.get("resposta_rascunho", ""))
        print(f"\nFontes do estado: {', '.join(estado.get('sources') or []) or '-'}")
        for v in _violacoes(estado):
            print(f"  ! {v['regra']}: {v['detalhe']}")
        acao = {"a": "aprovar", "e": "editar", "r": "rejeitar"}.get(entrada("[A]provar / [E]ditar / [R]ejeitar: ").strip().lower()[:1])
        if acao is None:
            print("Opção inválida.")
            continue
        revisor_id = usuario["id"]
        if usuario["papel"] != "medico":
            try:
                revisor_id = int(entrada("Revisão exige médico. ID do médico revisor: ").strip())
            except ValueError:
                print("ID inválido.")
                continue
        texto = _ler_texto(entrada) if acao == "editar" else None
        motivo = (entrada("Motivo (opcional): ").strip() or None) if acao == "rejeitar" else None
        try:
            estado = decidir(thread_id=estado["thread_id"], acao=acao, revisor_id=revisor_id, texto=texto, motivo=motivo)
        except (ValueError, PermissionError) as exc:
            print(f"Decisão não aceita: {exc}")
    return estado


def mostrar_final(estado: dict) -> None:
    print("\n--- resposta ---")
    print(estado.get("resposta_final") or (f"Erro: {estado['erro']}" if estado.get("erro") else "(sem resposta)"))
    resumo = estado.get("resumo_trace") or {}
    regras = [v["regra"] for v in _violacoes(estado)]
    print(f"[trace {estado.get('trace_id')} | {estado.get('etapa_atual')} | {resumo.get('tempo_total_ms', 0):.0f} ms"
          f"{' | regras: ' + ', '.join(regras) if regras else ''}]")


def modo_pergunta(usuario: dict, entrada: Entrada) -> None:
    app = grafo_assistente.criar_grafo_assistente()
    thread_id = grafo_assistente.novo_thread(usuario["id"])
    decidir = lambda **kw: grafo_assistente.decidir(app, **kw)  # noqa: E731
    ultimo_trace = None
    print(f"Olá, {usuario['nome']} ({usuario['papel']}). Conversa {thread_id}. Digite 'sair' para encerrar.")
    while True:
        try:
            pergunta = entrada("\nvocê> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not pergunta:
            continue
        if pergunta.lower() in SAIR:
            break
        if pergunta == "/trace":
            print(formatar(ler_eventos(ultimo_trace)))
            continue
        if pergunta == "/novo":
            thread_id = grafo_assistente.novo_thread(usuario["id"])
            print(f"Nova conversa: {thread_id}")
            continue
        if pergunta == "/historico":
            valores = app.get_state({"configurable": {"thread_id": thread_id}}).values
            for t in valores.get("historico_conversa", []):
                print(f"  [{t['trace_id']}] {t['intencao']} | paciente {t['paciente_id']} | {t['pergunta']}")
            continue
        estado = grafo_assistente.perguntar(app, pergunta, usuario=usuario, thread_id=thread_id)
        estado = revisar(estado, usuario, entrada, decidir)
        ultimo_trace = estado.get("trace_id")
        mostrar_final(estado)


def modo_atendimento(paciente_id: int, usuario: dict, entrada: Entrada) -> dict:
    app = grafo_atendimento.criar_grafo_atendimento()
    print(f"Atendimento automatizado do paciente {paciente_id}...")
    estado = grafo_atendimento.iniciar_atendimento(app, paciente_id, usuario=usuario)
    for e in estado.get("exames_pendentes") or []:
        print(f"  pendente: {e['tipo']} há {e['dias_pendente']} dias{' (ATRASADO)' if e['atrasado'] else ''}")
    for e in estado.get("exames_alterados") or []:
        print(f"  alterado: {e['tipo']} {e['valor']:g} {e.get('unidade') or ''} ({e['direcao']} da referência)")
    print("\nRaciocínio dos agentes:")
    for passo in estado.get("historico_decisoes") or []:
        print(f"  {passo}")
    estado = revisar(estado, usuario, entrada, lambda **kw: grafo_atendimento.decidir(app, **kw))
    mostrar_final(estado)
    return estado


def main(argv: list[str] | None = None, entrada: Entrada = input) -> int:
    parser = argparse.ArgumentParser(prog="python -m src.app.cli", description="Assistente médico (CLI)")
    parser.add_argument("modo", nargs="?", default="pergunta", choices=["pergunta", "atendimento", "grafos"])
    parser.add_argument("paciente_id", nargs="?", type=int, help="obrigatório no modo atendimento")
    parser.add_argument("--usuario", "-u", type=int, help="id do usuário (sem ele, a CLI pergunta)")
    args = parser.parse_args(argv)

    if args.modo == "grafos":
        print("FLUXO A — assistente\n" + grafo_assistente.desenhar())
        print("\nFLUXO B — atendimento\n" + grafo_atendimento.desenhar())
        return 0
    if args.modo == "atendimento" and args.paciente_id is None:
        parser.error("informe o paciente: atendimento <paciente_id>")

    erros = preparar_ambiente(precisa_indice=True)
    if erros:
        for e in erros:
            print(f"[erro] {e}", file=sys.stderr)
        return 1
    usuario = escolher_usuario(args.usuario, entrada)
    if usuario is None:
        print("[erro] usuário inválido.", file=sys.stderr)
        return 1
    if args.modo == "atendimento":
        estado = modo_atendimento(args.paciente_id, usuario, entrada)
        return 1 if estado.get("etapa_atual") == "erro" else 0
    modo_pergunta(usuario, entrada)
    return 0


if __name__ == "__main__":
    sys.exit(main())
