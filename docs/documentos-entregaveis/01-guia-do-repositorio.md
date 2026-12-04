# Guia do repositório

O repositório guarda um assistente virtual para a equipe médica de um hospital fictício, o Hospital Escola FIAP. O assistente responde perguntas sobre protocolos internos e sobre pacientes, e propõe condutas que só valem depois de aprovadas por um médico. O modelo de linguagem é o Llama 3.2 3B ajustado com os documentos do hospital. Todos os dados são sintéticos: nenhum paciente ou documento é real.

A primeira parte descreve as pastas. A segunda descreve cada arquivo, numa frase ou duas.

## Pastas

```
pos-tech-fiap-fase-3/
├── notebooks/          passo a passo de execução (preparação, treino, avaliação)
├── src/                código do assistente, organizado por assunto
├── scripts/            utilitários de linha de comando
├── data/               dados sintéticos, banco do hospital e conjuntos de avaliação
├── models/             receita do modelo no Ollama e modelo treinado (local)
├── analise/            relatórios e logs da execução mais recente
├── docs/               documentação, diagramas e prompts usados na geração de dados
├── terraform/          infraestrutura da máquina com GPU na AWS
├── tests/              testes automatizados
├── _historico/         resultados de execuções anteriores e documentação antiga
├── vectorstore/        índice de busca dos documentos internos (gerado, fora do git)
├── vectorstore_medquad/ índice de busca do MedQuAD (gerado, fora do git)
└── config.py, requirements.txt, pytest.ini, .env.example
```

`notebooks/` é por onde se roda o projeto. São três notebooks executados no Mac, na ordem do número, e um quarto que roda dentro da máquina da AWS durante o treino.

`src/` tem o código que os notebooks chamam. Cada subpasta cuida de um assunto: preparação dos dados, banco, busca nos documentos (RAG), modelos de linguagem, fluxos do assistente, segurança, registro de logs e avaliação.

`scripts/` reúne comandos avulsos: ligar e acessar a máquina da AWS, converter o modelo treinado, desenhar os fluxos, registrar um exame novo e rodar casos de teste reais.

`data/` guarda tudo que é dado. Os pacientes sintéticos ficam em planilhas CSV e no banco SQLite `hospital.db`. Os documentos do hospital (protocolos, procedimentos, laudos e receitas) ficam em texto. Há também os conjuntos de perguntas usados para avaliar o assistente e uma amostra do dataset de treino. Os arquivos grandes ou com dados pessoais falsos ficam fora do git.

`models/` tem o `Modelfile`, que diz ao Ollama como servir o modelo, e o prompt de sistema. O modelo treinado (`models/v2/`, cerca de 2 GB) fica só no computador, fora do git.

`analise/` guarda os números da execução mais recente: métricas, relatórios de cada etapa e exemplos de log de atendimentos. Execuções anteriores foram para `_historico/`.

`docs/` tem esta documentação (`documentos-entregaveis/`), os diagramas dos fluxos, o diário de cada treino e os prompts usados para gerar os dados.

`terraform/` descreve a máquina com GPU usada no treino, para que ela possa ser criada e destruída com um comando.

`tests/` tem os testes automatizados, que rodam sem custo, com um modelo falso no lugar dos modelos reais.

`_historico/` guarda resultados de treinos, avaliações e logs de execuções antigas, citados na análise de resultados, e a documentação que foi substituída por estes documentos.

## Arquivos

### Raiz

| Arquivo | O que faz |
|---|---|
| `config.py` | Configuração central: lê o `.env`, define modelos, endereços e caminhos, e confere se o ambiente está pronto antes de rodar. Também liga o LangSmith (`RASTREIO_LANGSMITH`) e bloqueia o rastreio padrão do LangChain, que enviaria dados sem mascarar. |
| `requirements.txt` | Bibliotecas Python do projeto, com versões. |
| `pytest.ini` | Configuração dos testes automatizados. |
| `.env.example` | Modelo do arquivo `.env`, sem os segredos. Mostra quais chaves e opções existem, incluindo as do LangSmith. |
| `.gitignore` | Lista do que não vai para o git: segredos, modelos, dados gerados e caches. |

### notebooks/

| Arquivo | O que faz |
|---|---|
| `01_preparacao.ipynb` | Gera os pacientes sintéticos, cria o banco, baixa o MedQuAD, gera os documentos e as perguntas com o Claude, anonimiza, faz a curadoria, monta o dataset, cria os índices de busca e roda os testes. |
| `02_treino_ec2.ipynb` | Comanda a máquina da AWS a partir do Mac: cria a instância, treina, converte o modelo, traz para o Mac, registra no Ollama e destrói a instância. |
| `ec2/treino_qlora.ipynb` | O treino em si. Roda dentro da instância da AWS, chamado pelo notebook 02. |
| `03_avaliacao_e_uso.ipynb` | Compara o modelo base com o treinado, mede a citação de fonte e o roteador, desenha os fluxos, roda os fluxos com casos reais e faz uma pergunta pela linha de comando. |

### src/app/

| Arquivo | O que faz |
|---|---|
| `cli.py` | Interface de linha de comando. O médico faz login, conversa com o assistente, pede o atendimento automatizado de um paciente e aprova, edita ou rejeita as sugestões. |

### src/data_prep/ (preparação dos dados)

| Arquivo | O que faz |
|---|---|
| `gerar_estruturados.py` | Gera os pacientes, exames, remédios, alergias, internações e usuários sintéticos, sem usar modelo de linguagem. |
| `pii_falsa.py` | Gera dados pessoais falsos no formato brasileiro (nome, CPF, telefone, endereço) para testar a anonimização. |
| `gerar_sinteticos.py` | Usa o Claude para escrever os documentos do hospital, as perguntas e respostas sobre eles e sobre os pacientes, e traduzir o MedQuAD. Registra custo e falhas. |
| `medquad.py` | Lê o MedQuAD (perguntas e respostas públicas de saúde, em inglês) e sorteia 400 pares. |
| `preprocessamento.py` | Limpa os textos: acentos, HTML, espaços e unidades de exame escritas de formas diferentes. |
| `anonimizacao.py` | Acha e mascara dados pessoais (CPF, telefone, nome...). É usado no dataset e também na saída do assistente. |
| `curadoria.py` | Remove exemplos ruins (curtos, longos, repetidos), troca a palavra "diagnóstico" e garante que toda resposta termine com a fonte. |
| `montar_dataset.py` | Converte os exemplos para o formato de conversa usado no treino e divide em treino, validação e teste. |
| `pipeline.py` | Roda a anonimização e a montagem do dataset na ordem certa e grava os relatórios. |

### src/db/ (banco do hospital)

| Arquivo | O que faz |
|---|---|
| `schema.sql` | Estrutura das tabelas: pacientes, exames, medicações, alergias, internações, usuários, alertas e condutas. |
| `seed.py` | Cria o banco do zero e carrega as planilhas sintéticas. |
| `consultas.py` | Consultas usadas pelo assistente: resumo do paciente sem dados pessoais, exames pendentes ou alterados, registro de alertas e de condutas. |

### src/dominio/

| Arquivo | O que faz |
|---|---|
| `catalogo.py` | Vocabulário do hospital: lista de protocolos, remédios de cada protocolo, faixas de referência de exames e alergias que conflitam com remédios. |

### src/rag/ (busca nos documentos)

| Arquivo | O que faz |
|---|---|
| `indexar.py` | Divide os documentos em trechos e cria o índice de busca por significado. |
| `retriever.py` | Busca os trechos mais parecidos com a pergunta, priorizando protocolos quando faz sentido. |
| `nos_rag.py` | Etapas da busca dentro do fluxo: reescrever a pergunta, buscar, filtrar por relevância, decidir se busca de novo e montar o contexto. |

### src/llm/

| Arquivo | O que faz |
|---|---|
| `fabrica_llm.py` | Ponto único para obter um modelo de linguagem conforme o papel: o modelo do hospital (Ollama) para responder, o Claude para classificar e filtrar, ou um modelo falso para testes. |

### src/chains/

| Arquivo | O que faz |
|---|---|
| `prompts.py` | Todos os textos enviados aos modelos: instrução do assistente, formato da resposta, classificador, filtro e aviso legal. |
| `roteador.py` | Classifica a pergunta (protocolo, paciente, conduta ou fora de escopo) e decide o próximo passo do fluxo. |

### src/grafos/ (fluxos do assistente)

| Arquivo | O que faz |
|---|---|
| `estados.py` | Define o que cada fluxo carrega de uma etapa para outra (pergunta, paciente, trechos, resposta, regras acionadas). |
| `grafo_assistente.py` | Fluxo A: responde perguntas do médico e pausa para revisão quando há conduta ou dose. |
| `nos_assistente.py` | Etapas do Fluxo A. |
| `grafo_atendimento.py` | Fluxo B: atendimento automatizado de um paciente (coleta dados, olha exames, emite alertas e sugere conduta). |
| `nos_atendimento.py` | Etapas (agentes) do Fluxo B. |
| `nos_revisao.py` | Etapas comuns aos dois fluxos depois da pausa: aplicar a decisão do médico e registrá-la no banco. |
| `execucao.py` | Roda um fluxo até o fim ou até a pausa, retoma com a decisão do médico e fecha o log. |

### src/seguranca/

| Arquivo | O que faz |
|---|---|
| `guardrails.py` | As dez regras de segurança (G1 a G10) aplicadas na entrada e na saída: acesso, ataque de instrução, dados pessoais, palavra proibida, revisão obrigatória, fonte, aviso legal e alergia. |
| `revisao_humana.py` | Regras da aprovação pelo médico: aprovar, editar ou rejeitar a sugestão. |

### src/observabilidade/ (logs)

| Arquivo | O que faz |
|---|---|
| `auditoria.py` | Grava um log de cada etapa de cada atendimento: ordem, tempo, modelo usado, tokens, fontes, regras acionadas e decisão do médico. |
| `callbacks.py` | Mede tempo e tokens de cada chamada a modelo de linguagem. |
| `ver_trace.py` | Mostra o log de um atendimento como uma linha do tempo legível. |
| `langsmith_rastreio.py` | Envia o trace de cada execução ao LangSmith com os dados pessoais mascarados. Desligado por padrão (`RASTREIO_LANGSMITH`). |

### src/avaliacao/

| Arquivo | O que faz |
|---|---|
| `avaliar_modelo.py` | Compara o modelo base com o treinado nas 67 perguntas de teste. |
| `avaliar_fonte_rag.py` | Mede se o modelo cita o protocolo certo quando recebe os trechos da busca. |
| `avaliar_rag.py` | Mede se a busca traz o protocolo certo entre os primeiros resultados. |
| `avaliar_roteador.py` | Mede os acertos do classificador de perguntas. |
| `avaliar_guardrails.py` | Roda os 38 casos de teste das regras de segurança. |
| `comparar_penalidade.py` | Compara dois valores da penalidade de repetição do modelo treinado. |

### scripts/

| Arquivo | O que faz |
|---|---|
| `ec2.sh` | Liga, desliga e acessa a instância da AWS, e copia arquivos de e para ela. |
| `converter_gguf.sh` | Converte o modelo treinado para o formato GGUF, que o Ollama lê, e o comprime. |
| `desenhar_grafos.py` | Desenha os dois fluxos em PNG, em `docs/diagramas/langgraph/`. |
| `novo_exame.py` | Registra um resultado de exame com a data de hoje, para mostrar que o assistente vê dados novos sem treinar de novo. |
| `traces_reais.py` | Roda perguntas fixas nos dois fluxos com os modelos reais e salva os logs em `analise/logs/exemplos/`. |

### terraform/

| Arquivo | O que faz |
|---|---|
| `main.tf` | A instância com GPU, a regra de rede (só acesso SSH, só do IP de quem criou) e o alarme que desliga a máquina parada. |
| `variables.tf` | Parâmetros: região, tipo de máquina, tamanho do disco. |
| `outputs.tf` | O que o Terraform mostra depois de criar (IP, ID da instância). |
| `versions.tf` | Versões do Terraform e do provedor AWS. |
| `user_data.sh.tftpl` | Script do primeiro boot: instala o Ollama e baixa o modelo base. |
| `terraform.tfvars.example` | Modelo do arquivo de variáveis locais. |
| `.terraform.lock.hcl` | Trava as versões exatas dos provedores. |

### tests/

| Arquivo | O que faz |
|---|---|
| `conftest.py` | Preparação comum: modelo falso e banco temporário. |
| `test_anonimizacao.py` | Anonimização contra 500 dados falsos de cada tipo. |
| `test_fase2_dados.py` | Preparação dos dados: limpeza, curadoria, formato do dataset e amostra. |
| `test_consultas.py` | Banco e consultas do prontuário. |
| `test_rag.py` | Busca com quatro documentos de exemplo (`tests/fixtures/documentos/`). |
| `test_grafos.py` | Os dois fluxos e a linha de comando, de ponta a ponta, com modelo falso. |
| `test_langsmith_rastreio.py` | O trace que iria ao LangSmith, conferido byte a byte sem nenhum dado pessoal do banco. |
| `test_guardrails.py` | As dez regras de segurança. |
| `test_auditoria.py` | O log de auditoria. |
| `test_config_modelo.py` | Que o `Modelfile` e o código usam as mesmas opções de geração. |

### data/

| Pasta ou arquivo | O que guarda |
|---|---|
| `synthetic/*.csv` | Pacientes, exames, medicações, alergias, internações e usuários sintéticos. |
| `synthetic/documentos/` | Os 98 documentos do hospital já anonimizados: 18 protocolos, 20 POPs, 30 laudos e 30 receitas. |
| `amostras/amostra_treino.jsonl` | Amostra do dataset de treino, versionada no git. |
| `avaliacao/` | Perguntas de avaliação do roteador, da busca (dois conjuntos) e casos de teste das regras de segurança. |
| `processed/` | Dataset montado (`train`, `val`, `test`) e arquivos intermediários da geração (fora do git). |
| `raw/` | Documentos com dados pessoais falsos, antes da anonimização, e o clone do MedQuAD (fora do git). |
| `hospital.db` | Banco SQLite do hospital (gerado, fora do git). |

### models/

| Arquivo | O que faz |
|---|---|
| `Modelfile` | Receita do Ollama: modelo, formato de conversa, prompt de sistema e opções de geração. |
| `system_prompt.txt` | Instrução de sistema do assistente, a mesma usada no treino. |
| `v2/` | Adapter LoRA e modelo GGUF da versão final (fora do git). |

### docs/

| Pasta ou arquivo | O que guarda |
|---|---|
| `documentos-entregaveis/` | Esta documentação, com imagens de código, gráficos e telas do LangSmith (`imagens/langsmith/`). |
| `diagramas/langgraph/` | PNG dos dois fluxos, gerados a partir do código. |
| `diagramas/arquitetura.drawio` | Diagrama da arquitetura (abre no draw.io). |
| `fine_tuning/diario_fine_tuning.md` | Uma linha por treino executado, com erros e números. O notebook 02 acrescenta as linhas. |
| `dados/prompts_geracao/` | Os prompts usados para gerar os dados com o Claude. São gravados pelo próprio código de geração. |

### analise/

| Pasta ou arquivo | O que guarda |
|---|---|
| `relatorios/*.json` | Relatórios da geração, anonimização, curadoria, guardrails, roteador, busca e comparação de modelos. |
| `relatorios/v2/` | Saídas do treino final (curva de loss, hiperparâmetros, perplexidade, notebook executado) e das avaliações feitas com ele. |
| `logs/exemplos/` | Logs de cinco atendimentos reais de teste e um resumo deles. |
| `logs/audit.jsonl` | Log contínuo do assistente, criado na primeira execução (fora do git). |

### _historico/

| Pasta | O que guarda |
|---|---|
| `relatorios/` | Treinos de teste e a primeira versão (`v1-teste`, `v1-completo`, `v2-teste`), avaliações antes de cada ajuste do RAG e da penalidade de repetição. |
| `logs/` | Logs dos atendimentos de teste antes das correções e o log contínuo das execuções anteriores. |
| `models/` | Adapter da primeira versão (fora do git). |
| `docs-historicas/` | Documentos anteriores, substituídos por esta documentação. |
