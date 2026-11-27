# Perguntas frequentes

Respostas curtas para as dúvidas mais comuns sobre o projeto. Para os detalhes técnicos, ver `docs/dados/fontes_dados.md`, `docs/fine_tuning/diario_fine_tuning.md` e `docs/desafios/desafios-e-contornos.md`.

## O que a fase de dados faz, em termos simples?

Prepara o material para ensinar o modelo. Como não há documentos reais do hospital, os textos foram criados: protocolos, procedimentos, laudos e receitas, todos falsos. Em cima deles, foram criadas perguntas e respostas, e um filtro removeu o que parecia dado de pessoa real e as respostas ruins. No fim, sobraram 666 exemplos.

## O Claude criou os dados falsos e também as perguntas e respostas?

Sim. O Claude escreveu os textos falsos e, a partir de cada um, escreveu perguntas que um médico faria, com a resposta esperada baseada só naquele texto. Também escreveu perguntas sobre pacientes falsos, usando o histórico deles (exames, alergias, remédios).

A exceção é o MedQuAD: essas perguntas e respostas são de fontes públicas e o Claude só as traduziu.

## O Claude pode errar? Um médico não montaria perguntas melhores?

Pode errar. Ele pode inventar um dado clínico que o texto não traz, escolher uma conduta que não está no protocolo, ou dar uma resposta que parece certa e não é. Um modelo mais capaz erra menos, mas não zero.

Sobre o critério: o Claude não escolheu as perguntas com visão clínica. Seguiu o pedido de gerar perguntas sobre cada texto. Um médico saberia quais perguntas importam na prática, quais respostas são perigosas se erradas e quais armadilhas (dose, alergia, contraindicação) merecem teste.

Hoje nenhum par foi revisado por médico, então a qualidade é desconhecida.

## As perguntas e respostas do Claude são clínicas?

São, mas não no sentido de "qual o nome do paciente". Exemplos reais do treino:

- Sobre protocolo: "Como o protocolo define pneumonia adquirida na comunidade?". A resposta traz a definição e a fonte (`PROT-PNEU-003`).
- Sobre paciente: "Com exame pendente há 16 dias e protocolo de anemia, quais dados faltam para avaliar anemia ferropriva?". A resposta diz quais dados faltam e não chuta.

Ressalvas: as perguntas foram formuladas pela mesma IA que escreveu o texto, então são mais fáceis de responder do que um caso real. As respostas sobre paciente dependem de dados falsos. E não há revisão médica.

## De onde o Claude tirou essas perguntas e respostas? Teve alguma base?

A base foi o próprio texto. O pedido ao Claude era gerar perguntas "que um médico faria" sobre o documento, com respostas fiéis ao texto e sem informação fora dele. Para as perguntas sobre pacientes, ele recebeu os dados falsos do paciente e um trecho de protocolo.

Além disso, ele usa o que aprendeu no treinamento. Esse conhecimento médico geral não tem fonte verificável, então pode haver erro que o texto não cobre.

O MedQuAD é a única parte com base externa real.

## Em que etapa entra o MedQuAD?

Em duas partes do projeto:

1. **Treino:** os 400 pares de perguntas e respostas em inglês foram traduzidos para português. Depois da limpeza, 251 foram para o treino.
2. **Busca (RAG):** tem um índice separado, com 1.092 trechos. Ao responder, o assistente pode pegar até 2 trechos desse índice, além dos protocolos do hospital.

## Por que não usar só o MedQuAD?

Porque ele ensina outra coisa. Tem perguntas e respostas gerais sobre doenças, de sites públicos de saúde. Não tem protocolos internos do hospital, dados de paciente, identificador de fonte (`PROT-CARD-001`) nem o comportamento de dizer "não há base suficiente" quando o texto não traz a informação.

O assistente precisa responder a partir de um protocolo ou do prontuário e citar de onde veio. Só com o MedQuAD, o modelo aprenderia medicina geral, mas não essa tarefa.

Por isso os textos e pacientes falsos foram criados: são o único jeito de ter exemplos desse formato sem usar dados reais. O MedQuAD dá o conhecimento médico de base.

## O que seriam "dados reais"?

Dados de pacientes do dia a dia de um hospital, mesmo que falsos. Os dados sintéticos são o mais próximo disso que o projeto tem: pacientes com exames, alergias, remédios e pendências, e protocolos no formato de hospital.

O que eles não são: não vêm de registros de hospital, então não têm a bagunça real (exames escritos de jeitos diferentes, dados faltando, erros de digitação).

## Se eu trabalhasse num hospital, dava para pular a etapa dos dados falsos?

Dava para trocar os dados falsos por registros reais, mas não é pular a etapa. Ela vira um processo de autorização:

- **Comitê de ética (CEP, e CONEP se houver seres humanos):** aprova o projeto antes de qualquer uso de dado.
- **Autorização da instituição:** diretoria ou comitê de pesquisa liberam os protocolos e a equipe. Trabalhar no hospital também exige cuidar do conflito de interesse.
- **LGPD:** dado de saúde é sensível. Anonimizar é remover identificação de verdade (nome, CPF, data, endereço, número de prontuário), não só trocar o nome.
- **Local de processamento:** dado de paciente não sai do hospital. Hoje o projeto envia texto ao Claude (API externa). Com dado real, isso só vale se o hospital aprovar; senão, o processamento tem que ser local.
- **Protocolos internos:** os documentos de conduta também precisam de liberação, mesmo sem paciente.

Sem CEP aprovado, o estudo não começa.

## Como o modelo fica "treinado" na minha máquina? Qual arquivo mostra isso?

O modelo é o Llama 3.2 3B, da Meta, já pronto. O treino não o reescreveu. Ele aprendeu um complemento pequeno, e esse complemento foi colado no modelo.

- `models/v2/adapter/adapter_model.safetensors` (18 MB): o complemento treinado. É o que o treino produziu.
- `models/v2/assistente-medico-q4_k_m.gguf` (2 GB): o modelo completo, com o complemento colado e comprimido para caber no computador. É esse arquivo que o Ollama carrega.
- `models/Modelfile`: a receita que diz ao Ollama para usar esse arquivo, com o texto de instrução e as opções de geração.

Conferência: `ollama show assistente-medico-ft` mostra `quantization Q4_K_M`, e o SHA-256 do `.gguf` começa com `004dba4e`, igual ao do modelo carregado.

## Por que o treino precisou do EC2?

Treinar exige uma placa de vídeo NVIDIA (o treino usa CUDA), e o Mac não tem. Mesmo que tivesse, o processo consumiria muita memória e levaria horas ou dias num Mac com 8 GB. O EC2 era uma máquina alugada com GPU NVIDIA T4, e o treino levou cerca de 2 h 30.

O EC2 não é mais necessário para rodar o modelo. Só seria preciso para treinar outra versão ou converter um modelo novo. Ele foi destruído, e os arquivos acima ficaram no Mac.

## O treino foi feito em duas etapas, uma com as perguntas falsas e outra com o MedQuAD?

Não. Foi uma etapa só, com os 532 exemplos misturados: 242 de documentos falsos, 39 de pacientes falsos e 251 do MedQuAD. Passaram duas vezes por todos (2 épocas, 134 passos), em ordem embaralhada. O modelo não aprendeu o MedQuAD depois de esquecer o resto.

## O que foi feito depois do treino?

1. **Colar:** o complemento foi unido ao Llama 3.2 3B, gerando o modelo completo.
2. **Comprimir:** o modelo completo foi convertido para GGUF e reduzido para Q4_K_M, para caber em 2 GB.
3. **Registrar no Ollama:** `ollama create` com o `Modelfile` criou `assistente-medico-ft`.

Depois vieram as avaliações:

1. **Comparação com o modelo base:** 67 perguntas de teste. O treinado mostrou repetição: 22 respostas entraram em loop até o limite de 1.024 tokens.
2. **Correção da repetição:** penalidade de repetição (`repeat_penalty` 1,15), no modelo e no app. Nenhuma resposta voltou a repetir.
3. **Citação de fonte com o RAG:** quando recebe o trecho do protocolo, o treinado cita o protocolo certo na maioria das perguntas (os números atualizados estão no item 10).
4. **Testes de fluxo:** protocolo, paciente e conduta, de ponta a ponta.
5. **Guardrails:** corrigidos a palavra "diagnóstico" que passava sem troca e a dose de exame confundida com remédio. Conduta sem paciente agora vai para revisão.
6. **Destruição do EC2**, para zerar o gasto na AWS.
7. **Primeiro commit** no git, sem coautoria.
8. **Ajuste da busca do RAG** (protocolo primeiro) e desenho dos grafos em PNG.
9. **Comparação de penalidade 1,10 × 1,15:** empate dentro da variação. Mantida 1,15.
10. **Busca e citação corrigidas:** a pergunta passou a ser reescrita em termos clínicos antes da busca, o filtro lê o trecho inteiro e o modelo recebe só os trechos mais relevantes. Num conjunto de 18 perguntas novas, escrito antes dos ajustes, o protocolo certo passou a chegar ao modelo em 17 (antes, 11), e o modelo treinado passou a citá-lo em 17 (antes, 11).

Pendente: demo, recriação do banco, testes de fluxo no Mac, revisão médica das perguntas e respostas e documentação final.

## Como ligar o modelo e interagir com ele?

Passos no Mac:

1. Confirmar que o Ollama está rodando: `curl http://localhost:11434/api/tags`.
2. Conferir os modelos: `ollama list` (devem aparecer `llama3.2:3b` e `assistente-medico-ft`).
3. Apontar o app para o Ollama do Mac. O `.env` aponta para o túnel do EC2 (`localhost:11435`), que está fechado. Sem editar o `.env`, sobrescrever por variável de ambiente: `OLLAMA_BASE_URL=http://localhost:11434`.
4. Usar `LLM_MODO=real`: o Claude faz roteador, filtro e alertas, e cada pergunta custa centavos. Em `LLM_MODO=fake` o modelo de resposta não é o real.
5. Recriar o banco com `src/db/seed.py` antes de mostrar. O `data/hospital.db` atual tem aprovações de conduta feitas pelos scripts de teste.
6. Rodar a CLI:

   ```
   cd "/Users/icaroamerico/Documents/Fiap/fase 3/pos-tech-fiap-fase-3"
   OLLAMA_BASE_URL=http://localhost:11434 LLM_MODO=real HF_HUB_OFFLINE=1 .venv/bin/python -m src.app.cli --usuario 1
   ```

   `--usuario 1` é o médico de teste. Digite a pergunta; `sair` encerra.

Perguntas de exemplo:
- "Qual o protocolo para dor torácica?" (deve citar `PROT-CARD-001`)
- "Quais exames estão pendentes ou alterados do paciente 12?" (dados do prontuário)
- "Qual conduta sugerir para o paciente 12?" (pausa para revisão humana)

Ressalvas para a demo: o modelo ainda erra (fonte errada, às vezes repetição, sugestões de conduta erradas). Apresente como estado atual, não como resultado clínico. Os dados são sintéticos; não use dado de paciente real.
