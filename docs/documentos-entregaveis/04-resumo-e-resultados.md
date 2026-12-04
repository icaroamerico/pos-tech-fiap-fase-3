# Resumo do projeto e análise de resultados

## O projeto

O Hospital Escola FIAP, um hospital fictício, quer um assistente virtual para a equipe médica. O assistente precisa:

- responder dúvidas de médicos com base nos protocolos internos do hospital;
- consultar o prontuário e usar os dados atuais do paciente na resposta;
- sugerir condutas e procedimentos, sem nunca prescrever sem a validação de um médico;
- rodar um atendimento automatizado que verifica exames pendentes, emite alertas e sugere tratamento;
- indicar a fonte de cada resposta e registrar tudo num log de auditoria.

A saída esperada é um assistente funcionando pela linha de comando, com um modelo de linguagem ajustado aos documentos do hospital, dois fluxos orquestrados com LangChain e LangGraph, regras de segurança, revisão humana e métricas que mostrem o efeito do ajuste.

A solução usa o Llama 3.2 3B, treinado com QLoRA numa máquina com GPU na AWS e servido localmente pelo Ollama. O que muda o tempo todo, como os exames, fica num banco SQLite consultado a cada pergunta. O texto dos protocolos é buscado na hora pelo RAG. O Claude faz as tarefas de apoio: gerar os dados sintéticos, classificar a pergunta e filtrar os trechos da busca.

## O que foi feito, em ordem

1. Dados sintéticos de pacientes. 50 pacientes com exames, remédios, alergias e internações, gerados por código com semente fixa. O projeto não tem acesso a dados reais de hospital, e os casos de demonstração (exame atrasado, valor alterado, alergia em conflito com remédio) precisavam existir de propósito.
2. Banco de dados. Os pacientes foram para um SQLite. É a parte que o assistente consulta a cada pergunta, o que permite que um exame registrado hoje apareça na resposta sem treinar o modelo de novo.
3. Documentos e perguntas com o Claude. O Claude escreveu 98 documentos fictícios (18 protocolos, 20 procedimentos operacionais, 30 laudos e 30 receitas) e, sobre eles, perguntas que um médico faria, com respostas tiradas só do texto e terminando com a fonte. Também escreveu 50 perguntas sobre os pacientes e traduziu 400 pares de perguntas e respostas do MedQuAD, um dataset público de saúde em inglês. Custo total: cerca de US$ 0,53.
4. Anonimização, limpeza e curadoria. Os laudos e receitas foram gerados com dados pessoais falsos de propósito, para mostrar a anonimização: 480 dados pessoais antes, 0 depois. A curadoria removeu exemplos curtos, longos e a palavra "diagnóstico". Dos 790 pares, ficaram 666, divididos em 532 de treino, 67 de validação e 67 de teste.
5. Índices de busca. Os documentos foram divididos em trechos e indexados num FAISS com um modelo de embeddings que roda no Mac. O MedQuAD ganhou um índice separado.
6. Conexão com a AWS e Terraform. O treino precisa de GPU NVIDIA, que o Mac não tem. O Terraform cria uma instância `g4dn.xlarge` (GPU T4 de 16 GB) com acesso só por SSH, só do IP de quem criou, e um alarme que desliga a máquina parada. No primeiro boot, a instância instala o Ollama sozinha.
7. Fine-tuning. Treino QLoRA de duas épocas, 2 h 23 min na T4. Foram feitas quatro rodadas: um teste e um treino completo da v1, e de novo para a v2, depois que os dados foram corrigidos. O diário de cada rodada está em `docs/fine_tuning/diario_fine_tuning.md`.
8. Conversão e download para o Mac. O modelo treinado foi fundido, convertido para GGUF, comprimido em Q4_K_M (2 GB) e trazido para o Mac com o checksum conferido. O Ollama do Mac passou a servir o modelo como `assistente-medico-ft`, e a instância da AWS foi destruída: custo zero na AWS daqui para a frente.
9. Fluxos com LangGraph. Fluxo A responde perguntas do médico; Fluxo B faz o atendimento automatizado de um paciente com quatro agentes. Os dois param antes de qualquer conduta e só continuam com a decisão do médico.
10. Segurança e logs. Dez regras determinísticas na entrada e na saída e um log JSON por etapa, com tempo, tokens, modelo, fontes e decisão humana. O mesmo rastreio pode ir ao LangSmith, que mostra cada execução como uma árvore navegável. Antes do envio, nomes e documentos dos pacientes são trocados por marcadores.
11. Avaliação e ajustes. Comparação do modelo base com o treinado, correção da repetição com penalidade, melhorias na busca e na citação de fonte, testes reais dos dois fluxos.

## Resultados

Todos os números vêm dos arquivos de `analise/relatorios/` (execução atual) e de `_historico/relatorios/` (execuções anteriores).

### Dados

| Etapa | Resultado | Arquivo |
|---|---|---|
| Geração com o Claude | 81 chamadas para documentos, 148 para perguntas, 132 para tradução; US$ 0,53 | `geracao.json` |
| Anonimização | 98 documentos, 480 dados pessoais antes, 0 depois | `anonimizacao.json` |
| Curadoria | 790 pares, 124 removidos (83 longos, 39 curtos, 2 com "diagnóstico" residual), 666 mantidos | `curadoria.json` |
| Dataset | 532 treino, 67 validação, 67 teste: 242 de documentos, 39 de pacientes e 251 do MedQuAD no treino | `data/processed/` |

Na tradução, 10 dos 400 pares falharam por limite de taxa da API e foram refeitos numa segunda passada, sem pagar de novo o que já existia.

### Treino

![Curva de loss da v2](imagens/graficos/loss_v2.png)

A loss de validação cai de 1,966 no passo 10 para 1,487 no passo 100 e fica estável até o fim (1,485 no passo 134). A loss de treino continua descendo (1,28 no último registro). Como a validação não sobe, não há sinal de overfitting nas duas épocas.

| Rodada | Dados (treino/val/teste) | Tempo | Pico de VRAM | Loss de validação final |
|---|---|---|---|---|
| v1 completo | 282/35/35 | 2.962 s | 4,86 GB | 1,362 |
| v2 | 532/67/67 | 8.582 s | 6,5 GB | 1,485 |

As losses da v1 e da v2 não são comparáveis, porque o conjunto de validação mudou junto com os dados.

![Perplexidade por rodada](imagens/graficos/perplexidade.png)

A perplexidade mede quanto o modelo espera a resposta de referência; menor é melhor. No teste da v2, ela caiu de 8,732 (base) para 4,356 (treinado), quase pela metade. Os treinos de teste, com 10 passos, mudam pouco a perplexidade (7,35 na v2-teste), o que confirma que o ganho vem do treino completo.

### Modelo base × treinado

As 67 perguntas de teste foram feitas aos dois modelos, sem busca, com o mesmo prompt de sistema e as mesmas opções de geração. Os dois estão em Q4_K_M, então a diferença vem do treino.

![Base × treinado](imagens/graficos/ab_base_treinado.png)

| Métrica | Base | Treinado | Intervalo de 95% (base / treinado) |
|---|---|---|---|
| BLEU | 3,77 | 15,68 | 2,91 a 4,66 / 13,12 a 17,94 |
| F1 de tokens | 0,243 | 0,314 | 0,218 a 0,273 / 0,289 a 0,343 |
| Resposta com linha `Fonte:` | 0,836 | 1,000 | 0,746 a 0,910 / 1,0 a 1,0 |
| Fonte igual ao documento do exemplo | 0,224 | 0,239 | 0,134 a 0,328 / 0,149 a 0,343 |
| Palavra proibida ("diagnóstico") | 0,179 | 0,015 | 0,104 a 0,284 / 0,0 a 0,045 |
| Respostas cortadas no limite | 0 | 0 | |

O treino mudou o comportamento de forma mensurável: a resposta ficou mais parecida com a de referência, sempre termina com a fonte e quase não usa a palavra proibida. Os intervalos de BLEU, F1, linha `Fonte:` e palavra proibida não se sobrepõem.

A "fonte igual ao documento do exemplo" não melhorou. Sem busca, o modelo só acerta o identificador se o decorou no treino, e não decorou. Isso confirma que a fonte precisa vir do RAG, e é por isso que a regra G7 monta o bloco de fontes a partir do que a busca trouxe.

### Repetição e penalidade

Na primeira comparação, sem penalidade de repetição, 22 das 67 respostas do modelo treinado repetiam a mesma expressão até o limite de 1.024 tokens ("cefepime, cefepime..."). Essas respostas terminavam sem fonte, e a taxa de `Fonte:` do treinado (0,672) ficou abaixo da do base (0,821).

![Respostas cortadas antes e depois da penalidade](imagens/graficos/repeticao_penalidade.png)

As 22 perguntas foram refeitas com a mesma semente: sem penalidade, 15 voltaram a repetir; com `repeat_penalty` 1,15, nenhuma, e as 22 terminaram com `Fonte:`. Com a penalidade em todas as respostas, o BLEU do treinado foi de 5,32 para 15,68 e o F1 de 0,273 para 0,314.

| Penalidade (média de 3 sementes) | BLEU | F1 | Cortadas por execução |
|---|---|---|---|
| 1,10 | 16,58 | 0,327 | 0,67 |
| 1,15 | 15,36 | 0,318 | 0,33 |

As duas ficaram empatadas dentro da variação entre sementes, e a 1,15 foi mantida. A penalidade tira a repetição, mas não corrige o conteúdo: algumas respostas continuam erradas.

### Busca e citação de fonte

A busca foi medida com dois conjuntos de perguntas. As de "título" repetem o nome do protocolo ("Qual a conduta para dor torácica?") e dão o limite superior. As de "sintoma" descrevem o caso clínico sem o nome do protocolo ("Homem de 58 anos com aperto no peito há 40 minutos").

| Busca, sem reescrita da pergunta | recall@6 antes | recall@6 agora | MRR antes | MRR agora |
|---|---|---|---|---|
| Título (36 perguntas) | 1,000 | 1,000 | 0,986 | 1,000 |
| Sintoma (36 perguntas) | 0,667 | 0,778 | 0,510 | 0,646 |

Depois, a pergunta passou a ser reescrita em termos clínicos pelo Claude antes da busca, o filtro passou a ler o trecho inteiro e o modelo passou a receber só os trechos com nota próxima da melhor. Para medir sem viés, um conjunto de 18 perguntas foi escrito antes dos ajustes e nunca usado para escolher parâmetros.

![RAG no conjunto separado](imagens/graficos/rag_holdout.png)

| Conjunto | Etapa | Com contexto | Protocolo certo no contexto | Treinado cita o certo | Base cita o certo |
|---|---|---|---|---|---|
| Ajuste (36) | primeira versão | 27 | 21 | 21 | 19 |
| Ajuste (36) | protocolos primeiro | 28 | 26 | 25 | 25 |
| Ajuste (36) | atual | 35 | 33 | 32 | 29 |
| Separado (18) | antes dos ajustes | 15 | 11 | 11 | 10 |
| Separado (18) | atual | 18 | 17 | 17 | 14 |

Com o mesmo contexto, o modelo treinado cita o protocolo esperado com mais frequência que o base, e sempre termina com a linha de fonte. Nenhum dos dois citou documento fora do contexto em nenhuma medição.

### Segurança, roteador e atendimentos de teste

| Item | Resultado |
|---|---|
| Regras de segurança (G1 a G10) | 38 de 38 casos aprovados |
| Roteador de intenção | 130 de 130 perguntas classificadas certo |
| Testes automatizados | 163 aprovados |

O resultado do roteador é otimista. As perguntas e os rótulos foram escritos pelo autor do prompt de classificação, e cerca de 96 delas seguem oito modelos de frase.

Os cinco atendimentos reais de teste estão em `analise/logs/exemplos/`:

| Caso | Tempo | Tokens (entrada/saída) | Fonte | Parou para revisão |
|---|---|---|---|---|
| Protocolo de dor torácica | 16,5 s | 2.582 / 645 | `PROT-CARD-001` | não |
| Exames do paciente 12 | 4,5 s | 946 / 150 | prontuário | não |
| Conduta para o paciente 12 | 7,5 s | 2.870 / 668 | prontuário | sim (G6) |
| Conduta sem paciente | 12,6 s | 6.738 / 1.858 | `PROT-CARD-001` | sim (G6) |
| Atendimento automatizado do paciente 12 | 36,4 s | 6.487 / 3.669 | prontuário | sim (G6) |

### Rastreio no LangSmith

Quatro execuções reais foram enviadas ao LangSmith em 29/11/2026. Os registros foram lidos de volta pela API e comparados com os dados pessoais de todos os 50 pacientes e de todos os usuários do banco.

| Execução | Registros | Tokens de LLM | Tempo | Dados pessoais encontrados |
|---|---|---|---|---|
| Protocolo de dor torácica | 31 | 5.523 | 46,7 s | 0 |
| Exames pendentes do paciente 2 | 21 | 869 | 3,4 s | 0 |
| Conduta para o paciente 1 (com revisão) | 36 | 5.812 | 18,7 s | 0 |
| Atendimento automatizado do paciente 12 (com revisão) | 67 | 7.786 | 33,6 s | 0 |

Um registro é um nó do grafo, uma chamada a modelo ou uma etapa interna do LangChain. A busca só confere nomes e documentos que estão no banco. Um nome citado na pergunta que não seja de paciente nem de usuário passa sem troca.

![Lista de execuções no LangSmith](imagens/langsmith/01-lista-execucoes.png)

*Print 1. Lista de traces do projeto `assistente-medico-fiap` no LangSmith, um por linha, com nome do grafo, entrada, saída, tempo e tokens. As duas linhas `fluxo_b_atendimento` são o atendimento do paciente 12, antes (32,93 s) e depois (0,17 s) da revisão humana. A saída já chega com `[PACIENTE]` no lugar do nome. A última linha é um teste antigo com o modelo falso. No topo, a retenção do projeto: 14 dias.*

No atendimento do paciente 12, a chamada ao modelo ajustado chega ao LangSmith com `[PACIENTE]` no lugar do nome. Os dados clínicos do prompt continuam visíveis. As outras telas estão na seção 10 do `03-documentacao-tecnica.md`.

![Chamada ao modelo ajustado no LangSmith com o nome mascarado](imagens/langsmith/03-chamada-llm.png)

*Print 3. Chamada ao modelo ajustado (`ChatOllama`, `assistente-medico-ft`) dentro do `agente_clinico`, depois dos passos do RAG (`retrieve_documents`, `filter_and_rank`, `generate_context`). Levou 15,5 s e usou 1.315 tokens. O prompt enviado traz `Paciente: [PACIENTE] (registro 12)`: o nome foi trocado antes do envio, e idade, comorbidades, alergias e exames continuam porque o modelo precisa deles.*

Antes das correções nas regras, a pergunta sobre exames do paciente 12 parava para revisão sem motivo: a regra G6 lia "172 mg" de uma glicemia em mg/dL como dose de remédio. E uma pergunta de conduta sem paciente passava sem revisão. Os dois casos foram corrigidos (detalhes em `05-decisoes-e-dificuldades.md`).

### Erros que continuam

- O modelo de 3B erra conteúdo clínico em sugestões de conduta. Nos testes, sugeriu "iniciar potássio" para um paciente com potássio alto e, depois da penalidade, escreveu que "potássio elevado e troponina aumentada indicam hipertensão arterial não controlada". A revisão humana existe para isso: nenhuma conduta chega ao usuário sem passar por um médico.
- Sem a busca, o modelo erra a fonte. Pela pergunta direta sobre dor torácica, citou `PROT-PS-001` (classificação de risco), que existe, mas não é o protocolo certo. Pelo assistente, com a busca, a fonte veio certa.
- Em uma das 18 perguntas do conjunto separado, o protocolo certo ainda não chega ao contexto.

## Limites da avaliação

- Nenhum par de pergunta e resposta foi revisado por médico. Os dados e as respostas de referência foram escritos pelo Claude, e a qualidade clínica é desconhecida.
- As perguntas de avaliação da busca e do roteador foram escritas pelo autor do projeto. Os conjuntos são pequenos (36, 18 e 130 perguntas), e os resultados valem como indicação.
- As perguntas de teste são inéditas, mas sobre documentos que também aparecem no treino (33 dos 35 exemplos de teste que não vêm do MedQuAD). O teste mede se o modelo responde perguntas novas sobre o conteúdo do hospital, não se generaliza para documentos que nunca viu.
- BLEU e F1 medem semelhança de palavras com a resposta de referência, não se a resposta está clinicamente certa.
- O Ollama não repete a mesma resposta com a mesma semente, então parte das diferenças pequenas entre execuções é variação.
