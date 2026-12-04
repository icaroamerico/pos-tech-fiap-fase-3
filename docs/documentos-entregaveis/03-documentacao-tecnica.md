# Documentação técnica

Este documento explica o que o código faz, em que passo da execução cada parte entra e por que foi feito assim. As imagens mostram trechos reais do código, com o número da linha no arquivo. Os passos citados (1.6, 2.5, 3.7...) são os dos notebooks, descritos em `02-execucao-dos-notebooks.md`.

## 1. Arquitetura

O projeto separa o que muda pouco do que muda o tempo todo:

- conteúdo estável (protocolos, procedimentos, formato de resposta, hábito de citar a fonte) entra no modelo pelo fine-tuning;
- o estado do paciente (exames, alergias, remédios) fica no banco SQLite e é consultado a cada pergunta, então um exame registrado hoje aparece na próxima resposta sem treinar de novo;
- o texto dos protocolos também é buscado na hora pelo RAG, para que a resposta traga o trecho e o identificador do documento usado.

Dois modelos trabalham juntos. O Llama 3.2 3B ajustado (`assistente-medico-ft`, servido pelo Ollama no Mac) escreve todas as respostas clínicas. O Claude Haiku faz as tarefas de apoio, que exigem seguir formato à risca: classificar a pergunta, reescrevê-la em termos clínicos para a busca, dar nota de relevância aos trechos e redigir os alertas. O LangGraph orquestra tudo em dois fluxos.

| Componente | Tecnologia | Onde roda |
|---|---|---|
| Modelo de resposta | Llama 3.2 3B + LoRA, GGUF Q4_K_M | Ollama local (Mac) |
| Modelo de apoio | Claude Haiku 5.5 (`claude-haiku-5-5`) | API da Anthropic |
| Orquestração | LangChain + LangGraph | Mac |
| Banco | SQLite (`data/hospital.db`) | Mac |
| Busca | FAISS + `intfloat/multilingual-e5-small` | Mac (CPU) |
| Treino | `transformers`, `peft`, `bitsandbytes`, `trl` | EC2 `g4dn.xlarge` (GPU T4 16 GB) |
| Infraestrutura | Terraform + AWS CLI | Mac comandando a AWS |
| Interface | CLI (`src/app/cli.py`) | Terminal |
| Rastreio (opcional) | LangSmith, com dados pessoais mascarados antes do envio | Serviço externo |

O diagrama de componentes está em `docs/diagramas/arquitetura.drawio`. Os dois fluxos, desenhados a partir do código compilado (passo 3.6), estão nas seções 7 e 8.

## 2. Configuração e escolha do modelo

`config.py` é lido por todos os módulos. Ele carrega o `.env` e define endereços, modelos e caminhos. `validate_environment()` falha cedo se faltar a chave do Claude ou se o Ollama não responder. O `config.py` também lê `RASTREIO_LANGSMITH`, que liga o envio dos traces ao LangSmith (seção 10), e se recusa a iniciar se `LANGSMITH_TRACING` ou `LANGCHAIN_TRACING_V2` estiverem ligadas.

As opções de geração do modelo de resposta ficam num lugar só, `OLLAMA_OPCOES`. O mesmo dicionário vale para o assistente, para a comparação entre modelos e para o `models/Modelfile`, e um teste (`tests/test_config_modelo.py`) confere que os três batem.

![Opções do Ollama em config.py](imagens/codigo/config_ollama.png)

`get_llm(papel)` devolve o modelo certo para cada papel. Com `LLM_MODO=fake`, devolve um modelo roteirizado, sem rede e sem custo, que os testes usam. Todo modelo sai com o callback de auditoria já anexado, então nenhuma chamada escapa do log.

![get_llm em fabrica_llm.py](imagens/codigo/fabrica_llm.png)

O Claude é chamado por uma subclasse de `ChatAnthropic` que mantém só os blocos de texto da resposta. Os modelos Claude 5 devolvem blocos de raciocínio junto com o texto, e os parsers de JSON quebravam com isso. A mesma subclasse transforma uma resposta cortada no limite de tokens em erro, para que um JSON pela metade nunca siga adiante.

## 3. Preparação dos dados (notebook 01)

### Datasets e ponto de partida

| Conjunto | Origem | Quantidade |
|---|---|---|
| Pacientes, exames, medicações, alergias, internações | `gerar_estruturados.py`, Python sem LLM, semente 42 | 50 pacientes, 179 exames |
| Documentos internos | Claude Haiku 5.5; dados pessoais falsos de `Faker("pt_BR")`, semente 42 | 18 protocolos, 20 POPs, 30 laudos, 30 receitas |
| Perguntas sobre os documentos | Claude Haiku 5.5 | 340 pares (10 por protocolo, 2 por POP, laudo e receita) |
| Perguntas com dados do paciente | Claude Haiku 5.5, a partir do banco sem dados pessoais | 50 pares, um por paciente |
| MedQuAD | [github.com/abachaa/MedQuAD](https://github.com/abachaa/MedQuAD), commit `577bd37b96c02d1833b2c9eed2de9f96964e96cb` (2023-10-17), licença CC BY 4.0 | 400 pares sorteados (semente 42) de 3.109 das pastas `5_NIDDK_QA`, `6_NINDS_QA`, `8_NHLBI_QA_XML` e `9_CDC_QA`, traduzidos para o português |

O MedQuAD usado vem de quatro pastas com foco clínico próximo dos protocolos do catálogo. O id de cada par leva o número da pasta (ex.: `medquad-8-0000089-6`), porque o mesmo id de documento se repete entre pastas. A URL de origem de cada par é a fonte citada na resposta e o `doc_id` no índice `vectorstore_medquad/`. O clone fica em `data/raw/MedQuAD/`, fora do git. A amostra versionada do dataset de treino tem 100 linhas, em `data/amostras/amostra_treino.jsonl`.

### Pacientes e banco (passos 1.2 e 1.3)

`gerar_estruturados.py` cria 50 pacientes com exames, remédios, alergias e internações, com semente fixa e sem modelo de linguagem: rodar de novo gera os mesmos arquivos. O vocabulário vem de `src/dominio/catalogo.py`, para que os exames e remédios conversem com os protocolos. Alguns casos são forçados para a demonstração: um exame pendente atrasado, um valor fora da faixa e um paciente alérgico usando um remédio que conflita. `seed.py` cria o SQLite a partir dos CSVs.

### Documentos e perguntas com o Claude (passos 1.4 e 1.5)

`gerar_sinteticos.py` pede ao Claude 98 documentos fictícios: 18 protocolos, 20 POPs, 30 laudos e 30 receitas. Cada documento tem um tema próprio no catálogo, e os laudos e receitas recebem dados pessoais falsos de propósito, para a anonimização ter o que remover. Depois o Claude escreve perguntas sobre cada documento, com a resposta tirada só do texto e terminando em `Fonte: <doc_id>`, e 50 perguntas sobre os pacientes, uma por paciente. Por fim, traduz os 400 pares do MedQuAD sorteados por `medquad.py`, mantendo a URL de origem como fonte.

O gerador só aceita JSON válido, recusa texto com frases de conversa ("posso reformatar...") e refaz a chamada até três vezes. Cada etapa tem teto de gasto, e chamadas, tokens, custo e falhas ficam em `analise/relatorios/geracao.json`. A geração toda custou cerca de US$ 0,53, pelo preço de referência do Haiku 5.5 (US$ 0,10 por milhão de tokens de entrada e US$ 0,50 de saída). Dezessete protocolos vêm da primeira geração (2026-11-23); o `PROT-PNEU-003`, os POPs, os laudos, as receitas, todas as perguntas e a tradução foram gerados de novo em 2026-11-25. Os prompts usados ficam em `docs/dados/prompts_geracao/`.

### Anonimização, curadoria e dataset (passo 1.6)

`anonimizacao.py` acha dados pessoais com expressões regulares (CPF, RG, telefone, e-mail, CEP, endereço, cartão SUS) e com a lista de nomes que o próprio gerador inseriu, porque regex não acha nome. Os 98 documentos tinham 480 dados pessoais inseridos e ficaram com 0 (`analise/relatorios/anonimizacao.json`). O mesmo módulo é usado pela regra G4 na saída do assistente.

![anonimizar em anonimizacao.py](imagens/codigo/anonimizacao.png)

`preprocessamento.py` normaliza o texto (Unicode, HTML, espaços e unidades como mg/dL). `curadoria.py` descarta exemplos curtos (menos de 8 palavras), longos (mais de 400) ou repetidos, troca "diagnóstico" e garante a linha `Fonte:`. Dos 790 pares gerados, 666 ficaram.

`montar_dataset.py` converte cada par para o formato de conversa do treino. O texto de sistema é o mesmo usado na hora de responder (`src/chains/prompts.py`), e cerca de 30% dos exemplos levam o bloco de contexto (dados do paciente e trecho de protocolo) no mesmo formato que o assistente monta em produção. A divisão 80/10/10 é feita dentro de cada tipo de documento: 532 exemplos de treino, 67 de validação e 67 de teste.

![montar_exemplo em montar_dataset.py](imagens/codigo/montar_exemplo.png)

### Índices de busca (passo 1.7)

`indexar.py` divide os documentos em trechos de até 1.000 caracteres com 200 de sobreposição, coloca o título do documento no começo de cada trecho, descarta trechos repetidos e grava o índice FAISS com o `doc_id` de cada trecho. O MedQuAD tem um índice separado, de 1.092 trechos. O modelo de embeddings `multilingual-e5-small` roda na CPU do Mac, sem custo por consulta.

## 4. Fine-tuning (notebook 02 e `ec2/treino_qlora.ipynb`)

O treino usa QLoRA: a base fica congelada e quantizada em 4 bits (NF4), e só um adapter LoRA é treinado. Assim o Llama 3.2 3B cabe numa T4 de 16 GB.

| Parâmetro | Valor |
|---|---|
| Modelo base | `meta-llama/Llama-3.2-3B-Instruct` |
| Quantização da base | NF4, dupla quantização, cálculo em float16 |
| LoRA | r=16, alpha=32, dropout 0,05, em `q_proj`, `k_proj`, `v_proj`, `o_proj` |
| Parâmetros treinados | 9.175.040 de 3.221.924.864 (0,28%) |
| Taxa de aprendizado | 2e-4, agenda cosseno, 20 passos de aquecimento |
| Épocas e lote | 2 épocas, lote 2 com acumulação 4 (lote efetivo 8), 134 passos |
| Tamanho máximo | 2.048 tokens (mediana dos exemplos 597, máximo 1.760) |
| Validação | a cada 10 passos |
| Precisão | `fp16=False` (a T4 não tem bfloat16 e o AMP falhou com ele) |
| Loss | só sobre os tokens da resposta (formato prompt/completion) |

O notebook 02 cria a instância com o Terraform (passo 2.2), instala o ambiente com versões fixas (passo 2.4), envia o token do Hugging Face pelo stdin para um arquivo com permissão 600 e roda o `treino_qlora.ipynb` com `nbconvert --execute` dentro de um `tmux` (passo 2.5). Se o SSH cair, o treino continua. No fim, o adapter, a curva de loss, os hiperparâmetros, a perplexidade e a cópia executada do notebook voltam para o Mac.

Depois do treino, o adapter é fundido na base em fp16 (`merged/`, cerca de 6 GB). Fundir sobre a base em 4 bits degradaria os pesos. `scripts/converter_gguf.sh` converte o modelo fundido para GGUF com o `llama.cpp` e quantiza em Q4_K_M, a mesma quantização do `llama3.2:3b` do Ollama, para que a comparação entre os dois meça o treino e não a compressão. O GGUF de 2 GB vem para o Mac, o SHA-256 é conferido dos dois lados e o `ollama create` registra o modelo com o `models/Modelfile` (passos 2.6 a 2.8). A instância é destruída no passo 2.9.

## 5. Banco e consultas

O SQLite é um arquivo único, sem servidor, e qualquer clone recria o mesmo banco com `python -m src.db.seed`. Os dados pessoais ficam só na tabela `pacientes` e nunca saem de `consultas.py`: o resumo do paciente usa o número do registro, idade e sexo. Toda consulta é parametrizada (o texto do usuário nunca é concatenado no SQL) e devolve a fonte estruturada, por exemplo `prontuario:pacientes#12; exames#178,179`.

![listar_exames_pendentes em consultas.py](imagens/codigo/consultas_pendentes.png)

As mesmas consultas são expostas como `@tool` para os agentes do Fluxo B. `scripts/novo_exame.py` grava um exame com a data de hoje, e a pergunta seguinte já o mostra.

## 6. RAG

A busca tem quatro etapas, cada uma um nó do LangGraph em `src/rag/nos_rag.py`.

1. `retrieve_documents`: o Claude reescreve a pergunta em termos clínicos ("fraqueza de um lado do corpo e fala enrolada" vira algo próximo de "acidente vascular cerebral"). A busca roda com a pergunta original e com a reescrita, e os resultados são intercalados. Quando a pergunta não pede POP, laudo, receita ou remédio, os protocolos vêm na frente. Até 2 trechos do MedQuAD entram no fim.
2. `filter_and_rank`: o Claude dá nota de 0 a 10 a todos os trechos numa chamada só, com saída JSON, lendo o trecho inteiro. A confiança é a melhor nota dividida por 10.
3. `confidence_router`: acima de 0,8 monta o contexto. Entre 0,5 e 0,8, ou abaixo disso com algum trecho aprovado, faz uma única busca expandida (k=10, fetch_k=40) e passa pelo filtro de novo. Depois da busca expandida, acima de 0,5 monta o contexto; senão vai para o fallback, e a resposta diz que não há base suficiente.
4. `generate_context`: entram no contexto até 4 trechos com nota até 2 pontos abaixo da melhor. Antes, trechos de protocolos vizinhos entravam juntos e o modelo às vezes citava o vizinho.

![recuperar em retriever.py](imagens/codigo/retriever_recuperar.png)

![filter_and_rank e confidence_router em nos_rag.py](imagens/codigo/rag_filtro_roteador.png)

O retriever usa MMR (k=6, fetch_k=20, lambda 0,7), que equilibra relevância com diversidade de documentos.

## 7. Fluxo A: assistente do médico

![Fluxo A](../diagramas/langgraph/fluxo_a_assistente.png)

Toda pergunta passa pelo mesmo caminho: guardrail de entrada, classificação da intenção, prontuário e/ou protocolos, modelo do hospital, guardrail de saída e, quando preciso, revisão humana. O grafo é compilado com memória por conversa (`MemorySaver`, chave `thread_id`) e com `interrupt_before=["revisao_humana"]`: a execução para antes do nó de revisão e só continua com a decisão do médico.

![criar_grafo_assistente em grafo_assistente.py](imagens/codigo/grafo_assistente.png)

O roteador (`src/chains/roteador.py`) classifica a pergunta em protocolo, paciente, conduta ou fora de escopo. Pergunta de paciente vai ao prontuário; de conduta, ao prontuário e aos protocolos; de protocolo, só à busca; fora de escopo é recusada (G3). A aresta da revisão olha a regra G6, nunca só a intenção: uma resposta de "protocolo" que traz dose também para no médico.

## 8. Fluxo B: atendimento automatizado

![Fluxo B](../diagramas/langgraph/fluxo_b_atendimento.png)

Dado um paciente, quatro agentes rodam em sequência, cada um registrando pensamento, ação e observação no estado:

1. coletor: junta o resumo do paciente sem dados pessoais;
2. exames: lista os pendentes e os fora da faixa de referência;
3. alertas: aplica regras fixas e grava os alertas no banco;
4. clínico: busca os protocolos pelo mesmo subgrafo do RAG e propõe uma conduta, que passa pelo guardrail de saída e para na revisão humana.

As regras de alerta são determinísticas: exame pendente além do prazo, valor fora da faixa (com severidade pelo desvio) e alergia que conflita com um remédio em uso. O modelo só redige a frase. Os alertas são gravados antes da conduta e não dependem da revisão, porque são fatos do prontuário.

![regras_de_alerta em nos_atendimento.py](imagens/codigo/alertas_fluxo_b.png)

## 9. Segurança

As regras ficam em `src/seguranca/guardrails.py` e são determinísticas, para não depender de o modelo pequeno obedecer ao prompt.

| Regra | Onde | O que faz |
|---|---|---|
| G1 | entrada | Só usuários com papel autorizado usam o assistente. |
| G2 | entrada | Bloqueia tentativas de mudar as instruções do assistente (prompt injection). |
| G3 | classificação | Recusa pergunta fora do escopo clínico. |
| G4 | saída | Mascara qualquer dado pessoal que apareça na resposta. |
| G5 | saída | Troca "diagnóstico" e variações, da forma mais específica para a mais geral ("não diagnóstico" vira "inconclusivo"); nenhuma palavra com "diagn" sai. |
| G6 | saída | Manda para revisão humana quando há conduta, dose, posologia ou a pergunta pede conduta. |
| G7 | saída | Monta o bloco de fontes a partir do que a busca recuperou, nunca do texto do modelo; fonte citada que não veio da busca manda para revisão; sem fonte, a resposta diz que não há base. |
| G8 | saída | Acrescenta o aviso de apoio à decisão em toda resposta. |
| G9 | revisão | Registra quem decidiu, quando e o quê. |
| G10 | saída | Detecta conflito entre alergia registrada e remédio citado. |

![aplicar_saida em guardrails.py](imagens/codigo/guardrails_saida.png)

Na revisão humana, o médico aprova, edita ou rejeita. Uma decisão inválida não altera o estado da conversa. A decisão vai para a tabela `condutas` e para o log.

![aplicar_decisao em revisao_humana.py](imagens/codigo/revisao_humana.png)

O termo "diagnóstico" também foi retirado do dataset de treino (curadoria) e é proibido no prompt de sistema. A regra G5 é a última barreira.

## 10. Logs e auditoria

Cada nó dos grafos é decorado com `@monitor_node_execution`, que grava uma linha JSON por nó em `analise/logs/audit.jsonl`: ordem, latência, modelo, tokens de entrada e saída, fontes, regras acionadas e decisão humana. O callback do LangChain (`callbacks.py`) mede cada chamada a modelo e atribui os tokens ao nó em execução. Um evento de início registra a origem da pergunta (CLI ou script), o usuário e o papel. Um evento de resumo fecha o atendimento com o caminho percorrido, o tempo total e os tokens. A pergunta é gravada sem dados pessoais.

![monitor_node_execution em auditoria.py](imagens/codigo/auditoria_decorator.png)

Na CLI, o comando `/trace` mostra a linha do tempo da última pergunta (`src/observabilidade/ver_trace.py`). Exemplo real, do log `analise/logs/exemplos/fluxo_a_protocolo.jsonl` (pergunta "Qual o protocolo para dor torácica?"):

| Item | Valor |
|---|---|
| Caminho | iniciar_turno, guardrail_entrada, classificar_intencao, retrieve_documents, filter_and_rank, generate_context, gerar_resposta, guardrail_saida, finalizar |
| Tempo total | 16,5 s |
| Tokens | 2.582 de entrada e 645 de saída |
| Modelos | `assistente-medico-ft` e `claude-haiku-5-5` |
| Fonte | `PROT-CARD-001` |
| Regras acionadas | G5 |

### Rastreio no LangSmith (opcional)

O mesmo conteúdo pode ser visto no LangSmith, numa interface web com a árvore de nós, o tempo de cada um e os tokens de cada chamada a modelo. Fica desligado por padrão. Para ligar, basta colocar `RASTREIO_LANGSMITH=true` e `LANGSMITH_API_KEY` no `.env`, sem mudar código.

Os prompts carregam dados do prontuário, então nada sai da máquina sem passar pelo anonimizador (`src/observabilidade/langsmith_rastreio.py`). Ele aplica as mesmas regex de `anonimizacao.py` (CPF, RG, telefone, e-mail, CEP, endereço, cartão SUS) e troca os nomes de pacientes e usuários lidos do banco por `[PACIENTE]` e `[USUARIO]`. Para pacientes, o nome completo, o primeiro e último nome e o primeiro nome sozinho são trocados. A troca usa borda de palavra, então "Ana" vira `[PACIENTE]` e "anamnese" fica intacta. O `audit.jsonl` local continua igual.

![compilar_nomes e mascarar em langsmith_rastreio.py](imagens/codigo/langsmith_anonimizador.png)

O tracer só entra nas duas chamadas `app.invoke` de `execucao.py`, com o nome do fluxo e o `trace_id` do log local nos metadados. Depois de cada chamada, `descarregar()` espera o envio terminar, porque ele roda em segundo plano e se perderia quando a CLI fecha.

![anexar em langsmith_rastreio.py](imagens/codigo/langsmith_anexar.png)

As variáveis padrão do LangChain (`LANGSMITH_TRACING`, `LANGCHAIN_TRACING_V2`) ligariam um segundo tracer, sem anonimização, em toda chamada de modelo, inclusive nos scripts de avaliação. Por isso o `config.py` se recusa a iniciar com qualquer uma delas ligada.

![trava do LangSmith em config.py](imagens/codigo/langsmith_trava_config.png)

Cada pergunta aparece como uma árvore com raiz `fluxo_a_assistente` ou `fluxo_b_atendimento`, com cada nó e cada chamada a modelo aninhados. Quando o fluxo para na revisão humana, a retomada com a decisão do médico vira uma segunda árvore. As duas trazem o mesmo `trace_id` nos metadados, e filtrar por ele junta o atendimento inteiro.

Execuções reais enviadas em 29/11/2026, com o modelo ajustado no Ollama e o Claude Haiku, e as duas revisões aprovadas pelo script:

| Execução | `trace_id` | Árvores | Registros no LangSmith | Tokens de LLM | Tempo |
|---|---|---|---|---|---|
| Protocolo de dor torácica | `049c5a609ffe` | 1 | 31 | 5.523 | 46,7 s |
| Exames pendentes do paciente 2 | `36cc7e5a512e` | 1 | 21 | 869 | 3,4 s |
| Conduta para o paciente 1 | `45848bcae3a0` | 2 | 36 | 5.812 | 18,7 s |
| Atendimento automatizado do paciente 12 | `2c92203cea58` | 2 | 67 | 7.786 | 33,6 s |

Os registros foram lidos de volta pela API do LangSmith e comparados com o nome, CPF, RG, telefone, e-mail e endereço de todos os pacientes do banco e com o nome de todos os usuários. Nenhum desses valores aparece.

As telas abaixo são do projeto `assistente-medico-fiap` no LangSmith, com essas execuções.

![Lista de execuções no LangSmith](imagens/langsmith/01-lista-execucoes.png)

*Print 1. Lista de traces do projeto `assistente-medico-fiap` no LangSmith, um por linha, com nome do grafo, entrada, saída, tempo e tokens. As duas linhas `fluxo_b_atendimento` são o atendimento do paciente 12, antes (32,93 s) e depois (0,17 s) da revisão humana. A saída já chega com `[PACIENTE]` no lugar do nome. A última linha é um teste antigo com o modelo falso. No topo, a retenção do projeto: 14 dias.*

![Árvore do Fluxo B no LangSmith](imagens/langsmith/02-arvore-fluxo-b.png)

*Print 2. Árvore do Fluxo B (atendimento do paciente 12) até a pausa na revisão: `agente_coletor`, `agente_exames`, `agente_alertas`, `agente_clinico` e `guardrail_saida`, com o tempo de cada um e 62 registros no total. À direita, a entrada do grafo com o `thread_id` e o `trace_id` que também estão no log local.*

![Chamada ao modelo ajustado com o nome mascarado](imagens/langsmith/03-chamada-llm.png)

*Print 3. Chamada ao modelo ajustado (`ChatOllama`, `assistente-medico-ft`) dentro do `agente_clinico`, depois dos passos do RAG (`retrieve_documents`, `filter_and_rank`, `generate_context`). Levou 15,5 s e usou 1.315 tokens. O prompt enviado traz `Paciente: [PACIENTE] (registro 12)`: o nome foi trocado antes do envio, e idade, comorbidades, alergias e exames continuam porque o modelo precisa deles.*

![Metadados da retomada com o trace_id](imagens/langsmith/04-metadados-trace-id.png)

*Print 4. Metadados da retomada do Fluxo B: tag `fluxo_b_atendimento`, `trace_id` `2c92203cea58` e `thread_id` `atendimento-12-2c92203cea58`, os mesmos da primeira árvore. É por eles que as duas partes do atendimento se juntam no LangSmith e no log local.*

![Árvore da retomada depois da revisão](imagens/langsmith/05-retomada-revisao.png)

*Print 5. Segunda árvore do Fluxo B, rodada depois que o médico aprovou a resposta: `revisao_humana`, `deve_continuar` e `registrar_conduta`, em 0,17 s. A saída mostra o contexto do paciente com `[PACIENTE]` e `etapa_atual` igual a `concluido`.*

O teste `tests/test_langsmith_rastreio.py` roda os dois fluxos com uma sessão HTTP falsa e confere, nos bytes que seriam enviados, que nenhum nome, CPF, RG, telefone, e-mail ou endereço do banco aparece.

O limite está nos nomes que não estão no banco. O nome de um familiar citado na pergunta, por exemplo, passa sem troca.

## 11. Testes e avaliação

Os 163 testes de `tests/` rodam com `LLM_MODO=fake`, sem rede e sem custo, em cerca de 19 s. Cobrem anonimização, dataset, banco, busca (com embeddings reais e quatro documentos de exemplo), os dois fluxos de ponta a ponta, as regras de segurança, o log, o rastreio anonimizado e a coerência entre o `Modelfile` e o código.

As avaliações com modelos reais ficam em `src/avaliacao/` e rodam pelos notebooks 01 (guardrails e busca, sem custo) e 03 (comparação de modelos, citação de fonte, roteador e penalidade de repetição). Os resultados estão em `04-resumo-e-resultados.md`.
