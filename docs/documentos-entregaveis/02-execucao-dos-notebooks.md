# Execução dos notebooks

Este documento acompanha os notebooks na ordem em que rodam. Cada passo traz o texto da célula de explicação que está no próprio notebook e uma imagem do código da célula que ele executa. As imagens mostram só o código: os notebooks não foram executados para este documento, e os resultados citados vêm dos arquivos de `analise/relatorios/` da execução indicada.

| Notebook | Onde roda | O que faz | Trava de custo |
|---|---|---|---|
| `notebooks/01_preparacao.ipynb` | Mac | dados sintéticos, banco, MedQuAD, geração com o Claude, anonimização, curadoria, índices do RAG e testes | `GERAR_COM_CLAUDE` |
| `notebooks/02_treino_ec2.ipynb` | Mac, comandando o EC2 | cria a instância com GPU, treina, converte para GGUF, registra no Ollama do Mac e destrói a instância | `EXECUTAR` |
| `notebooks/ec2/treino_qlora.ipynb` | EC2 (chamado pelo 02) | fine-tuning QLoRA do Llama 3.2 3B | é chamado pelo 02 |
| `notebooks/03_avaliacao_e_uso.ipynb` | Mac, com o Ollama local | avaliações, desenho dos grafos, testes reais dos fluxos e uma pergunta pela CLI | `PERMITIR_CLAUDE` e `RODAR_LENTOS` |

Com as travas no padrão (desligadas), "Executar tudo" roda só os passos sem custo. Os notebooks 01 e 03 foram executados assim, do começo ao fim, sem erro. O notebook 02 não foi executado nesse formato: o treino da v2 rodou com o mesmo script de treino, disparado à mão por SSH dentro de um `tmux` (ver `docs/fine_tuning/diario_fine_tuning.md`), e os passos 2.6 a 2.9 (GGUF, checksum, registro no Ollama e destruição) são a automação desses comandos, que ainda não rodou de ponta a ponta.

## 1. Preparação dos dados (`notebooks/01_preparacao.ipynb`)

Roda no Mac e não usa GPU. Prepara tudo o que o treino e o assistente precisam:

| Passo | O que faz | Custo |
|---|---|---|
| 1.1 | confere o ambiente | nenhum |
| 1.2 | gera os pacientes sintéticos (CSVs em `data/synthetic/`) | nenhum |
| 1.3 | cria o banco SQLite `data/hospital.db` | nenhum |
| 1.4 | baixa o MedQuAD e sorteia a amostra de 400 pares | nenhum |
| 1.5 | gera com o Claude os documentos, as perguntas e respostas e a tradução do MedQuAD | API do Claude (cerca de US$ 0,50) |
| 1.6 | anonimiza, faz a curadoria e divide em treino, validação e teste | nenhum |
| 1.7 | cria os índices do RAG (protocolos e MedQuAD) | nenhum |
| 1.8 | testes, guardrails e busca do RAG | nenhum |

Os dados gerados pelo Claude já estão no repositório (`data/synthetic/` e `data/processed/`), e o modelo atual foi treinado com eles. Por isso o passo 1.5 só roda com `GERAR_COM_CLAUDE = True`. A geração é retomável: o que já existe não é pago de novo.

Antes de abrir o notebook, no terminal, na raiz do repositório:

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env    # depois preencha as chaves
```

O kernel pode ser qualquer Python 3.10 ou mais novo: os passos rodam no `.venv` por subprocesso, um processo novo por célula. Por isso qualquer célula pode ser repetida sozinha depois da célula de configuração.

Próximo: `02_treino_ec2.ipynb`.

### Configuração

Acha a raiz do repositório e define `rodar()`, que executa cada passo como um comando de terminal, num processo novo, com o Python do `.venv` e a saída aparecendo na célula. Cada processo lê o `.env` do zero.

Dois ambientes de execução: `SEM_CUSTO` força `LLM_MODO=fake` e apaga a chave do Claude, então nada pago roda por engano; `COM_CLAUDE` usa a API de verdade. `GERAR_COM_CLAUDE` (desligado por padrão) é a única trava de custo deste notebook, e `TETO_USD` limita o gasto estimado de cada etapa da geração.

![Configuração](imagens/notebooks/01_preparacao/configuracao.png)

### 1.1 Conferir o ambiente

Versões das bibliotecas principais e se o `.env` existe. O conteúdo do `.env` não é mostrado.

![1.1 Conferir o ambiente](imagens/notebooks/01_preparacao/1.1.png)

### 1.2 Pacientes sintéticos

`src/data_prep/gerar_estruturados.py` escreve em `data/synthetic/` os CSVs de usuários, pacientes, internações, exames, medicações e alergias. A geração é determinística: rodar de novo produz os mesmos arquivos.

![1.2 Pacientes sintéticos](imagens/notebooks/01_preparacao/1.2.png)

### 1.3 Banco SQLite

Recria `data/hospital.db` a partir dos CSVs. Alertas e condutas gravados antes são apagados: este passo também limpa o banco depois de testes.

![1.3 Banco SQLite](imagens/notebooks/01_preparacao/1.3.png)

### 1.4 MedQuAD

Clona o repositório público do MedQuAD em `data/raw/MedQuAD/` (fora do git) e sorteia, com semente fixa, os 400 pares em inglês que vão para a tradução (`data/processed/medquad_en.jsonl`).

![1.4 MedQuAD](imagens/notebooks/01_preparacao/1.4.png)

### 1.5 Geração com o Claude (pago)

Quatro etapas, nesta ordem:
- `docs`: protocolos, POPs, laudos e receitas fictícios, com dados pessoais falsos (`data/raw/documentos/`);
- anonimização dos documentos, para as perguntas serem geradas sobre o texto já sem dados pessoais;
- `qa`: perguntas e respostas sobre os documentos e sobre os pacientes sintéticos;
- `medquad`: tradução dos 400 pares do MedQuAD.

Cada etapa tem teto de gasto (`TETO_USD`) e fica registrada em `analise/relatorios/geracao.json`.

![1.5 Geração com o Claude (pago)](imagens/notebooks/01_preparacao/1.5.png)

### 1.6 Anonimização, curadoria e divisão

A anonimização lê `data/raw/documentos/` (fora do git) e grava os documentos sem dados pessoais em `data/synthetic/documentos/`. Num clone novo, sem `data/raw/documentos/`, ela é pulada e valem os documentos do repositório.

A curadoria remove pares curtos, longos ou com a palavra proibida, e a divisão (com semente fixa) grava `data/processed/{train,val,test}.jsonl`. Depois, as checagens: nenhuma resposta com "diagn" e toda resposta terminando com a linha `Fonte:`.

![1.6 Anonimização, curadoria e divisão](imagens/notebooks/01_preparacao/1.6.png)

### 1.7 Índices do RAG

Os embeddings (`intfloat/multilingual-e5-small`) rodam no Mac. Cria `vectorstore/` (documentos internos) e `vectorstore_medquad/`. A primeira execução baixa o modelo de embeddings (cerca de 470 MB).

![1.7 Índices do RAG](imagens/notebooks/01_preparacao/1.7.png)

### 1.8 Conferências sem modelo

- testes automatizados com o LLM fake;
- casos dos guardrails G1 a G10 (`analise/relatorios/metricas_guardrails.json`);
- busca do RAG, sem LLM: o documento esperado aparece entre os primeiros trechos (`analise/relatorios/rag.json`).

![1.8 Conferências sem modelo](imagens/notebooks/01_preparacao/1.8.png)

## 2. Treino no EC2 e modelo no Ollama do Mac (`notebooks/02_treino_ec2.ipynb`)

O treino precisa de uma GPU NVIDIA (CUDA), que o Mac não tem. Este notebook roda no Mac e comanda uma instância `g4dn.xlarge` (GPU T4) na AWS:

| Passo | O que faz |
|---|---|
| 2.1 | confere o acesso ao Llama 3.2 no Hugging Face |
| 2.2 | cria a instância com o Terraform |
| 2.3 | espera a instalação inicial (Ollama e `llama3.2:3b`) |
| 2.4 | prepara o EC2: ambiente de treino, token e dados |
| 2.5 | treina (teste rápido e treino completo) e traz o adapter e os relatórios |
| 2.6 | converte o modelo para GGUF Q4_K_M no EC2 |
| 2.7 | traz o GGUF para o Mac e confere o checksum |
| 2.8 | registra o modelo no Ollama do Mac |
| 2.9 | destrói a infraestrutura |

**Custo:** a instância custa cerca de US$ 0,53 por hora. Uma execução completa leva cerca de 3 horas (US$ 1,50 a US$ 2). O notebook só faz algo com `EXECUTAR = True` na célula de configuração.

**Se uma célula falhar no meio:** rode a célula 2.9 para destruir a infraestrutura. Como rede de segurança, um alarme do CloudWatch desliga a instância depois de 60 minutos ociosa, mas o disco continua cobrando até a destruição.

**Requisitos:**
- notebook 1 concluído (`data/processed/` pronto);
- AWS CLI configurado e Terraform instalado;
- par de chaves `fiap-gpu` na AWS e o arquivo `~/.ssh/fiap-gpu.pem`;
- `HF_TOKEN` no `.env`, de uma conta que aceitou a licença do Llama 3.2;
- Ollama instalado no Mac (passo 2.8);
- `caffeinate -i` num terminal, para o Mac não dormir durante o treino.

O treino em si está em `notebooks/ec2/treino_qlora.ipynb`. Ele roda dentro do EC2: este notebook envia, executa e traz a cópia executada para `analise/relatorios/<rodada>/notebook_treino.ipynb`.

Antes de abrir o notebook, no terminal, na raiz do repositório:

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env    # depois preencha as chaves
```

O kernel pode ser qualquer Python 3.10 ou mais novo: os passos rodam no `.venv` por subprocesso, um processo novo por célula. Por isso qualquer célula pode ser repetida sozinha depois da célula de configuração.

Próximo: `03_avaliacao_e_uso.ipynb`.

### Configuração e trava de custo

Mesma função `rodar()` do notebook 01, mais `ec2()` e `ec2_saida()`, que passam por `scripts/ec2.sh`. O script acha a instância pela tag e consulta o IP atual a cada chamada, porque o IP muda a cada criação.

`EXECUTAR = False` é a trava: com ela, "Executar tudo" não cria nenhuma máquina paga. `RODADAS` define as rodadas de treino (um teste rápido e o treino completo) e o nome das pastas de saída, `models/<rodada>/` e `analise/relatorios/<rodada>/`. O token do Hugging Face é lido do `.env` e nunca aparece na tela.

![Configuração e trava de custo](imagens/notebooks/02_treino_ec2/configuracao.png)

### 2.1 Acesso ao Llama 3.2

O download do modelo falha no meio do treino se a licença não estiver aceita. A consulta usa o token do `.env` e não cobra nada.

![2.1 Acesso ao Llama 3.2](imagens/notebooks/02_treino_ec2/2.1.png)

### 2.2 Criar a infraestrutura

Instância com GPU, security group (só SSH, só do IP atual) e alarme de ociosidade. O plano é gravado num arquivo e aplicado do arquivo, então só é criado o que o plano mostrou.

![2.2 Criar a infraestrutura](imagens/notebooks/02_treino_ec2/2.2.png)

### 2.3 Esperar a instalação inicial

No primeiro boot a instância instala o Ollama e baixa o `llama3.2:3b`; leva de 10 a 20 minutos. O log fica em `/var/log/user-data.log` na instância.

![2.3 Esperar a instalação inicial](imagens/notebooks/02_treino_ec2/2.3.png)

### 2.4 Preparar o EC2

- ambiente de treino `~/venv-ft` com as versões testadas (o `trl` e o `transformers` mudam nomes de argumentos entre versões);
- token do Hugging Face enviado pelo stdin para `~/.hf_token` (permissão 600): não aparece em comando nem em log;
- dados de treino, prompt de sistema, script de conversão e o notebook de treino.

![2.4 Preparar o EC2](imagens/notebooks/02_treino_ec2/2.4.png)

### 2.5 Treinar

Cada rodada executa `treino_qlora.ipynb` no EC2 dentro do `tmux` (o treino continua mesmo se o SSH cair). O Ollama do EC2 é parado para liberar memória da GPU e religado no fim. O log termina com a linha `FIM <código de saída>`.

O teste rápido (20 exemplos, 10 passos) leva cerca de 15 minutos; o treino completo, cerca de 2 h 30. Ao fim de cada rodada, o adapter, as curvas, os hiperparâmetros, a perplexidade e o notebook executado vêm para o Mac, e o diário (`docs/fine_tuning/diario_fine_tuning.md`) ganha uma linha.

![2.5 Treinar](imagens/notebooks/02_treino_ec2/2.5.png)

### 2.6 Converter para GGUF

O Ollama não importa o modelo no formato do treino. `scripts/converter_gguf.sh` usa o `llama.cpp` para converter o modelo fundido (`models/<rodada>/merged/`) em GGUF e quantizar em Q4_K_M, a mesma quantização do `llama3.2:3b` do Ollama. Leva alguns minutos.

![2.6 Converter para GGUF](imagens/notebooks/02_treino_ec2/2.6.png)

### 2.7 Trazer o GGUF para o Mac

O arquivo tem cerca de 2 GB. O SHA-256 é comparado dos dois lados antes de seguir.

![2.7 Trazer o GGUF para o Mac](imagens/notebooks/02_treino_ec2/2.7.png)

### 2.8 Registrar o modelo no Ollama do Mac

Usa o `models/Modelfile` do repositório (mesmo template, prompt de sistema e opções de geração do assistente), apontando para o GGUF desta rodada. O Ollama do Mac precisa estar aberto.

![2.8 Registrar o modelo no Ollama do Mac](imagens/notebooks/02_treino_ec2/2.8.png)

### 2.9 Destruir a infraestrutura (irreversível)

Apaga a instância, o disco, o security group e o alarme: a partir daqui o custo na AWS é zero. Tudo o que estiver só no disco do EC2 se perde (o modelo fundido `merged/`, os checkpoints e os logs). O adapter, os relatórios e o GGUF já estão no Mac.

Rode esta célula também se o notebook parar no meio.

![2.9 Destruir a infraestrutura (irreversível)](imagens/notebooks/02_treino_ec2/2.9.png)

## Fine-tuning do Llama 3.2 3B com QLoRA (assistente médico do Hospital Escola FIAP) (`notebooks/ec2/treino_qlora.ipynb`)

O notebook 02 envia este notebook ao EC2 e o executa com `jupyter nbconvert --execute` dentro de um `tmux`. As células de código começam com o bloco de comentário O QUE / POR QUE / ABORDAGEM / IMPACTO. A cópia executada da v2, com todas as saídas (loss, perplexidade, exemplos de resposta), está em `analise/relatorios/v2/notebook_treino.ipynb`.

### T.1 Dependências

Célula só de comentário: mostra o comando que instala PyTorch, `transformers`, `peft`, `bitsandbytes`, `accelerate`, `datasets` e `trl` no ambiente `~/venv-ft` da instância. O notebook 02 faz essa instalação com as versões testadas, porque o `trl` e o `transformers` mudam nomes de argumentos entre versões.

![T.1 Dependências](imagens/notebooks/treino_qlora/t.1.png)

### T.2 Acesso ao Llama 3.2

O Llama 3.2 é um modelo com licença a aceitar no Hugging Face. A célula faz login com o token da variável de ambiente `HF_TOKEN` e para logo no começo se ele faltar, antes de qualquer download.

![T.2 Acesso ao Llama 3.2](imagens/notebooks/treino_qlora/t.2.png)

### T.3 Parâmetros da execução

Todos os hiperparâmetros ficam num dicionário só, que é salvo em `hiperparametros.json` no fim. `MODO_TESTE` (variável de ambiente) reduz o treino a 20 exemplos e 10 passos para validar o pipeline antes do treino completo. `EXECUCAO` dá nome à pasta de saída, então um retreino não apaga o modelo anterior.

![T.3 Parâmetros da execução](imagens/notebooks/treino_qlora/t.3.png)

### T.4 Dados

Carrega `train.jsonl`, `val.jsonl` e `test.jsonl`, gerados pelo notebook 01, no formato de mensagens (sistema, usuário, assistente). Na v2 foram 532 exemplos de treino, 67 de validação e 67 de teste.

![T.4 Dados](imagens/notebooks/treino_qlora/t.4.png)

### T.5 Tokenizer e tamanho dos exemplos

Aplica o template de chat do Llama 3.2 e conta os tokens de cada exemplo, para conferir se algum passa do limite `max_seq_len` (2048). Na v2: mediana de 597 tokens, máximo de 1.760, nenhum acima do limite.

![T.5 Tokenizer e tamanho dos exemplos](imagens/notebooks/treino_qlora/t.5.png)

### T.6 Quantização em 4 bits

Configura a carga da base em NF4 com dupla quantização e cálculo em float16 (a T4 não tem bfloat16 nativo). Em fp16 o modelo ocupa cerca de 6 GB só de pesos; em 4 bits, cerca de 2 GB.

![T.6 Quantização em 4 bits](imagens/notebooks/treino_qlora/t.6.png)

### T.7 Modelo base

Carrega o Llama 3.2 3B Instruct em 4 bits na GPU e liga o gradient checkpointing, que troca tempo de cálculo por memória. Na v2, a base ocupou 2,82 GB de memória de GPU.

![T.7 Modelo base](imagens/notebooks/treino_qlora/t.7.png)

### T.8 Adapter LoRA

Anexa matrizes LoRA (r=16, alpha=32, dropout 0,05) às quatro projeções de atenção (q, k, v, o). Só elas são treinadas: 9.175.040 parâmetros de 3,22 bilhões, ou 0,28%.

![T.8 Adapter LoRA](imagens/notebooks/treino_qlora/t.8.png)

### T.9 Treino

`SFTTrainer` com taxa de aprendizado 2e-4, 2 épocas, lote 2 com acumulação 4 (lote efetivo 8), aquecimento de 20 passos e agenda cosseno. A loss conta só os tokens da resposta. A cada 10 passos a loss de validação é medida. Na v2, o treino levou 8.581,7 s (2 h 23 min) com pico de 6,5 GB de VRAM.

![T.9 Treino](imagens/notebooks/treino_qlora/t.9.png)

### T.10 Curva de loss e registro

Salva `loss_history.json`, `hiperparametros.json` (com tempo e pico de memória) e `loss_curve.png`, com a loss de treino e a de validação no mesmo gráfico.

![T.10 Curva de loss e registro](imagens/notebooks/treino_qlora/t.10.png)

### T.11 Respostas do modelo treinado

Gera respostas para 5 perguntas do teste, com decodificação gulosa (reprodutível), e mostra lado a lado a resposta do modelo e a resposta de referência. É a primeira conferência de que o modelo aprendeu a terminar com a linha `Fonte:`.

![T.11 Respostas do modelo treinado](imagens/notebooks/treino_qlora/t.11.png)

### T.12 Mesmas perguntas no modelo base

`disable_adapter()` desliga o LoRA temporariamente e gera as respostas da base para as mesmas perguntas, sem carregar outra cópia do modelo.

![T.12 Mesmas perguntas no modelo base](imagens/notebooks/treino_qlora/t.12.png)

### T.13 Perplexidade

Mede a perplexidade da base e do modelo treinado nas 67 perguntas de teste, contando só os tokens da resposta. Quanto menor, mais o modelo espera a resposta de referência. Na v2: base 8,732, treinado 4,356.

![T.13 Perplexidade](imagens/notebooks/treino_qlora/t.13.png)

### T.14 Salvar o adapter

Salva só o adapter LoRA (cerca de 18 MB) e libera a memória da GPU para a fusão.

![T.14 Salvar o adapter](imagens/notebooks/treino_qlora/t.14.png)

### T.15 Fundir o adapter na base

Recarrega a base em fp16, sem quantização, aplica o adapter e funde os pesos em `merged/` (cerca de 6 GB). A fusão não é feita sobre a base em 4 bits porque degradaria os pesos. No modo teste, a fusão é pulada para economizar disco.

![T.15 Fundir o adapter na base](imagens/notebooks/treino_qlora/t.15.png)

## 3. Avaliação e uso (`notebooks/03_avaliacao_e_uso.ipynb`)

Roda no Mac, com o Ollama local servindo o modelo base (`llama3.2:3b`) e o fine-tuned (`assistente-medico-ft`).

| Passo | O que faz | Custo | Tempo no Mac (8 GB) |
|---|---|---|---|
| 3.1 | confere o Ollama, os modelos e o ambiente | nenhum | segundos |
| 3.2 | compara base × fine-tuned nas 67 perguntas de teste | nenhum | cerca de 1 h |
| 3.3 | citação de fonte com o contexto do RAG (36 + 18 perguntas) | Claude (centavos) | cerca de 1 h |
| 3.4 | acurácia do roteador (130 perguntas) | Claude (centavos) | minutos |
| 3.5 | penalidade de repetição 1,10 × 1,15 (opcional) | nenhum | cerca de 2 h |
| 3.6 | desenho dos grafos em PNG | nenhum | segundos |
| 3.7 | testes reais dos dois fluxos | Claude (centavos) | minutos |
| 3.8 | uma pergunta pela CLI | Claude (centavos) | segundos |
| 3.9 | limpar o banco | nenhum | segundos |

Os passos com Claude só rodam com `PERMITIR_CLAUDE = True`, e os passos longos só com `RODAR_LENTOS = True`.

**Requisitos:** notebooks 1 e 2 concluídos (ou o GGUF em `models/v2/` registrado com `cd models && ollama create assistente-medico-ft -f Modelfile`), o app do Ollama aberto e `ANTHROPIC_API_KEY` no `.env`.

Para conversar livremente com o assistente, use o terminal (a CLI lê do teclado):

```bash
OLLAMA_BASE_URL=http://localhost:11434 LLM_MODO=real .venv/bin/python -m src.app.cli -u 1
```

Usuários do banco: 1 e 2 são médicos, 3 é da enfermagem e 4 é administrativo. Depois de testar, rode o passo 3.9 para limpar o banco.

Antes de abrir o notebook, no terminal, na raiz do repositório:

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env    # depois preencha as chaves
```

O kernel pode ser qualquer Python 3.10 ou mais novo: os passos rodam no `.venv` por subprocesso, um processo novo por célula. Por isso qualquer célula pode ser repetida sozinha depois da célula de configuração.

### Configuração e travas

Mesma função `rodar()` dos outros notebooks. `LOCAL` aponta os processos para o Ollama do Mac (`localhost:11434`) com `LLM_MODO=real`, sem alterar o `.env`.

Duas travas, desligadas por padrão: `PERMITIR_CLAUDE` libera os passos que chamam o Claude (centavos por passo) e `RODAR_LENTOS` libera as avaliações longas no Ollama do Mac (de 1 a 2 h cada). `EXECUCAO` é a pasta de `analise/relatorios/` onde ficam as respostas. A função `cli()` roda a mesma CLI do terminal com respostas digitadas por uma lista.

![Configuração e travas](imagens/notebooks/03_avaliacao_e_uso/configuracao.png)

### 3.1 Ollama, modelos e ambiente

Os dois modelos precisam aparecer na lista. `config.validate_environment()` confere a chave do Claude e se o Ollama responde; não faz chamada paga.

![3.1 Ollama, modelos e ambiente](imagens/notebooks/03_avaliacao_e_uso/3.1.png)

### 3.2 Base × fine-tuned

As 67 perguntas de teste, com o mesmo prompt de sistema e as mesmas opções de geração do assistente nos dois modelos (`config.OLLAMA_OPCOES`). Mede BLEU, F1, linha `Fonte:`, fonte válida, palavra proibida e respostas cortadas, com intervalo de 95%. Saídas: `analise/relatorios/metricas_modelo.json` e `analise/relatorios/<execucao>/respostas_ab.jsonl`.

![3.2 Base × fine-tuned](imagens/notebooks/03_avaliacao_e_uso/3.2.png)

### 3.3 Citação de fonte com o contexto do RAG

Duas etapas para cada conjunto de perguntas:
- `contextos` passa cada pergunta pela busca do assistente (reescrita da pergunta e filtro de relevância com o Claude) e salva os trechos;
- `gerar` entrega o mesmo contexto salvo aos dois modelos e confere se citam o protocolo esperado.

Conjuntos: `ajuste` (36 perguntas, usadas para ajustar a busca) e `holdout` (18 perguntas escritas antes dos ajustes e nunca usadas para escolher parâmetros). Saídas em `analise/relatorios/<execucao>/`.

![3.3 Citação de fonte com o contexto do RAG](imagens/notebooks/03_avaliacao_e_uso/3.3.png)

### 3.4 Roteador

Classifica as 130 perguntas de `data/avaliacao/perguntas_avaliacao.jsonl` (protocolo, paciente, conduta ou fora de escopo) e compara com os rótulos. Os rótulos foram escritos pelo autor e não passaram por revisão: o resultado é otimista. Saída: `analise/relatorios/metricas_roteador.json`.

![3.4 Roteador](imagens/notebooks/03_avaliacao_e_uso/3.4.png)

### 3.5 Penalidade de repetição (opcional)

Sem penalidade, o fine-tuned repetia a mesma expressão até o limite de tokens. Este passo compara `repeat_penalty` 1,10 e 1,15 no fine-tuned, com três sementes cada. Saída: `analise/relatorios/v2/comparacao_penalidade.json`.

![3.5 Penalidade de repetição (opcional)](imagens/notebooks/03_avaliacao_e_uso/3.5.png)

### 3.6 Grafos em PNG

Desenha os dois grafos do LangGraph em `docs/diagramas/langgraph/`: o Fluxo A (assistente do médico) e o Fluxo B (atendimento automatizado).

![3.6 Grafos em PNG](imagens/notebooks/03_avaliacao_e_uso/3.6.png)

### 3.7 Testes reais dos dois fluxos

Três perguntas do Fluxo A (protocolo, paciente e conduta), uma conduta sem paciente e o atendimento do paciente 12 no Fluxo B. Grava os traces em `analise/logs/exemplos/`. A revisão humana é aprovada pelo próprio script, sem leitura: as condutas gravadas no banco não são revisões reais (o passo 3.9 limpa o banco). Com `RASTREIO_LANGSMITH=true` no `.env`, as cinco execuções também aparecem no LangSmith, com nomes e documentos dos pacientes trocados por marcadores; o `trace_id` impresso aqui é o mesmo dos metadados de lá.

![3.7 Testes reais dos dois fluxos](imagens/notebooks/03_avaliacao_e_uso/3.7.png)

Com `RASTREIO_LANGSMITH=true`, os dois atendimentos deste passo aparecem assim no LangSmith:

![Árvore do Fluxo B no LangSmith](imagens/langsmith/02-arvore-fluxo-b.png)

*Print 2. Árvore do Fluxo B (atendimento do paciente 12) no LangSmith, até a pausa na revisão: `agente_coletor`, `agente_exames`, `agente_alertas`, `agente_clinico` e `guardrail_saida`, com o tempo de cada um e 62 registros no total. À direita, a entrada do grafo com o `thread_id` e o `trace_id` do log local.*

![Árvore da retomada depois da revisão](imagens/langsmith/05-retomada-revisao.png)

*Print 5. Segunda árvore do mesmo atendimento, rodada depois que a revisão foi aprovada: `revisao_humana`, `deve_continuar` e `registrar_conduta`, em 0,17 s. A saída mostra o contexto do paciente com `[PACIENTE]` e `etapa_atual` igual a `concluido`.*

### 3.8 Uma pergunta pela CLI

A mesma CLI do terminal, com a resposta digitada por uma lista. O médico (usuário 1) pergunta sobre o protocolo de dor torácica; a resposta termina com as fontes e o aviso de apoio à decisão.

![3.8 Uma pergunta pela CLI](imagens/notebooks/03_avaliacao_e_uso/3.8.png)

### 3.9 Limpar o banco

Recria `data/hospital.db` a partir dos CSVs, apagando alertas e condutas gravados nos testes.

![3.9 Limpar o banco](imagens/notebooks/03_avaliacao_e_uso/3.9.png)
