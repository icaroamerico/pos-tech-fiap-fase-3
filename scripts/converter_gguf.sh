#!/usr/bin/env bash
# O QUE: converte o modelo fundido (merged/) para GGUF, quantiza em Q4_K_M e registra no Ollama do EC2.
# POR QUE: a versão do Ollama instalada não importa safetensors (exige MLX), não aceita --quantize q4_K_M
#          no `ollama create` e não carrega adapter LoRA; o caminho que funciona é GGUF via llama.cpp.
# ABORDAGEM: roda NA INSTÂNCIA (envie com scripts/ec2.sh ssh 'bash -s' < scripts/converter_gguf.sh <execucao>).
#            1) corrige tokenizer_class (o transformers 5 grava "TokenizersBackend", que o conversor não
#            conhece); 2) convert_hf_to_gguf.py -> f16; 3) llama-quantize -> Q4_K_M, a mesma quantização do
#            llama3.2:3b do Ollama, para o A/B comparar só o efeito do fine-tuning; 4) ollama create.
# IMPACTO: `ollama list` mostra assistente-medico-ft (Q4_K_M); o f16 intermediário é apagado para liberar disco.
#
# Uso (na instância): bash converter_gguf.sh <execucao> [nome_do_modelo]
set -euo pipefail

EXECUCAO="${1:?informe a execução (pasta em ~/pos-tech-fiap-fase-3/models/)}"
NOME="${2:-assistente-medico-ft}"
BASE="$HOME/pos-tech-fiap-fase-3/models"
MERGED="$BASE/$EXECUCAO/merged"
LLAMA="$HOME/llama.cpp"
F16="$BASE/$EXECUCAO/assistente-medico-f16.gguf"
Q4="$BASE/$EXECUCAO/assistente-medico-q4_k_m.gguf"

[ -d "$MERGED" ] || { echo "merged/ não encontrado em $MERGED"; exit 1; }
[ -d "$LLAMA" ] || git clone --depth 1 https://github.com/ggml-org/llama.cpp "$LLAMA"

# 1) tokenizer_class que o conversor reconhece (backup do original ao lado)
if grep -q '"TokenizersBackend"' "$MERGED/tokenizer_config.json"; then
  cp "$MERGED/tokenizer_config.json" "$MERGED/tokenizer_config.json.bak"
  sed -i 's/"TokenizersBackend"/"PreTrainedTokenizerFast"/' "$MERGED/tokenizer_config.json"
fi

# 2) safetensors -> GGUF f16 (usa o venv do treino, que já tem transformers e torch)
~/venv-ft/bin/pip install -q gguf sentencepiece protobuf 2>/dev/null || true
~/venv-ft/bin/python "$LLAMA/convert_hf_to_gguf.py" "$MERGED" --outfile "$F16" --outtype f16

# 3) f16 -> Q4_K_M
if [ ! -x "$LLAMA/build/bin/llama-quantize" ]; then
  cmake -S "$LLAMA" -B "$LLAMA/build" -DGGML_CUDA=OFF -DLLAMA_CURL=OFF >/dev/null
  cmake --build "$LLAMA/build" --target llama-quantize -j"$(nproc)" >/dev/null
fi
"$LLAMA/build/bin/llama-quantize" "$F16" "$Q4" Q4_K_M
rm -f "$F16"

# 4) Modelfile com o template e o system do modelo base, apontando para o GGUF quantizado
sudo systemctl start ollama && sleep 3
{
  echo "FROM $Q4"
  echo
  echo "TEMPLATE \"\"\"$(ollama show llama3.2:3b --template)\"\"\""
  echo
  echo "SYSTEM \"\"\"$(cat "$BASE/system_prompt.txt")\"\"\""
  echo
  # mesmas opções de config.OLLAMA_OPCOES (sem penalidade, o modelo fine-tuned repetia texto até o limite)
  echo "PARAMETER temperature 0.2"
  echo "PARAMETER num_predict 1024"
  echo "PARAMETER repeat_penalty 1.15"
  echo "PARAMETER repeat_last_n 128"
} > "$BASE/$EXECUCAO/Modelfile.gguf"
ollama create "$NOME" -f "$BASE/$EXECUCAO/Modelfile.gguf"
ollama show "$NOME" | sed -n '1,12p'
df -h / | tail -1
