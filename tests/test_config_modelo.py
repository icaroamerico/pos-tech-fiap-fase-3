# O QUE: confere que os PARAMETER do models/Modelfile são as mesmas opções que o app e a comparação A/B passam
#        ao Ollama (config.OLLAMA_OPCOES).
# POR QUE: o app passa as opções na chamada e o Modelfile vale para quem usa `ollama run`; se os dois divergirem,
#          o modelo se comporta diferente na demonstração e no assistente (por exemplo, sem penalidade de
#          repetição, o fine-tuned entra em loop).

import config


def _parametros_do_modelfile() -> dict:
    parametros = {}
    for linha in (config.RAIZ / "models" / "Modelfile").read_text(encoding="utf-8").splitlines():
        if linha.startswith("PARAMETER "):
            _, nome, valor = linha.split(maxsplit=2)
            parametros[nome] = float(valor) if "." in valor else int(valor)
    return parametros


def test_modelfile_tem_as_mesmas_opcoes_do_app():
    assert _parametros_do_modelfile() == config.OLLAMA_OPCOES


def test_conversor_gguf_grava_as_mesmas_opcoes():
    script = (config.RAIZ / "scripts" / "converter_gguf.sh").read_text(encoding="utf-8")
    for nome, valor in config.OLLAMA_OPCOES.items():
        assert f'echo "PARAMETER {nome} {valor}"' in script
