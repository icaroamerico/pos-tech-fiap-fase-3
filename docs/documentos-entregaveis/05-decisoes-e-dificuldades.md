# Decisões e dificuldades

A primeira parte explica as escolhas de arquitetura. A segunda conta o que deu errado no caminho e como foi resolvido. Os números vêm dos relatórios em `analise/relatorios/` e `_historico/relatorios/` e do diário de treino.

## Decisões

### Por que treinar na AWS

O treino QLoRA usa `bitsandbytes` e CUDA, que exigem uma GPU NVIDIA. O computador de desenvolvimento é um Mac com Apple Silicon e 8 GB de memória, sem CUDA. A instância `g4dn.xlarge` tem uma NVIDIA T4 de 16 GB, onde o Llama 3.2 3B em 4 bits cabe com folga (pico de 6,5 GB no treino da v2), e custa cerca de US$ 0,53 por hora ligada.

O Colab gratuito tem a mesma GPU, mas encerra sessões longas, e o treino completo levou 2 h 23 min. No EC2 o treino roda dentro de um `tmux` e continua mesmo se a conexão cair, e a mesma máquina faz a fusão e a conversão do modelo sem subir e baixar 6 GB pela internet. Nos primeiros testes, a instância também serviu o Ollama, porque as avaliações longas eram lentas no Mac.

### Por que Terraform

A instância cobra enquanto existe. Com o Terraform, ela é criada e destruída com um comando, sempre igual, e nada fica esquecido ligado na conta. A regra de rede abre só a porta SSH e só para o IP de quem criou; a porta do Ollama nunca é aberta, e o acesso é por túnel SSH. Um alarme do CloudWatch desliga a instância depois de 1 hora com CPU abaixo de 5%. Depois do treino final, a infraestrutura foi destruída e o custo na AWS foi a zero.

### Por que dados e perguntas sintéticos com o Claude

Não há documentos nem pacientes reais disponíveis, e usar dados reais de saúde exigiria aprovação de comitê de ética, autorização do hospital e anonimização conforme a LGPD. Os dados sintéticos permitem mostrar o processo inteiro sem esse risco.

O MedQuAD sozinho não serve para a tarefa. Ele tem perguntas gerais de saúde, em inglês, mas não tem protocolos internos, dados de paciente, identificadores de documento nem o comportamento de dizer "não há base suficiente". O assistente precisa responder a partir de um protocolo ou do prontuário e citar de onde veio, então os documentos e as perguntas nesse formato foram escritos pelo Claude. O MedQuAD entrou traduzido como conhecimento médico geral, com a URL de origem como fonte.

O Claude escreve português técnico coerente, segue o formato JSON pedido e gerou tudo por cerca de US$ 0,53. O papel de geração ficou com o Haiku 5.5: o Sonnet parava no limite de tokens antes de terminar um documento.

A ressalva é que nenhum par foi revisado por médico. O Claude pode inventar dado clínico ou escolher uma conduta que não está no protocolo, e as perguntas foram escritas pela mesma IA que escreveu os textos, então são mais fáceis que perguntas reais.

### Por que o Claude também no apoio

Classificar a pergunta, reescrevê-la para a busca e dar nota aos trechos exigem saída em JSON exato. O modelo de 3B não segue formato com confiabilidade, e um erro ali muda o caminho do fluxo. O Claude Haiku faz essas tarefas por centavos. A resposta clínica continua vindo sempre do modelo treinado.

### Por que o Llama 3.2 3B

É da família LLaMA, treina com QLoRA numa T4 e, comprimido em Q4_K_M, ocupa 2 GB e roda no Mac de 8 GB. O 1B seria mais rápido, mas escreve pior em português. O modelo exige aceitar a licença da Meta no Hugging Face.

### Por que o Ollama

O Ollama serve o modelo no Mac, sem CUDA, por uma API local que o LangChain usa com `ChatOllama`. Os dados do paciente não saem da máquina na hora de gerar a resposta, e depois do treino o custo de uso é zero. O formato GGUF em Q4_K_M é o mesmo do `llama3.2:3b` que o Ollama distribui, então base e treinado são comparados na mesma compressão.

### Por que um banco de dados

O fine-tuning grava conhecimento estável no modelo. O exame de ontem não está no modelo. Um banco consultado a cada pergunta traz o estado atual do paciente, e `scripts/novo_exame.py` mostra isso: um exame gravado hoje aparece na próxima resposta. O SQLite é um arquivo só, sem servidor, recriado com um comando a partir dos CSVs. As consultas são parametrizadas e não devolvem dados pessoais.

### Por que RAG além do fine-tuning

O modelo treinado aprendeu o formato e o hábito de citar a fonte, mas não decorou os identificadores: sem busca, acertou o documento do exemplo em só 24% das perguntas de teste. Com a busca, a fonte vem do trecho recuperado, a regra G7 confere a citação, e um protocolo pode ser corrigido sem treinar de novo. Os embeddings rodam no Mac (`multilingual-e5-small`), porque o Claude não oferece embeddings e assim a busca não tem custo por consulta.

### Por que LangGraph e regras determinísticas

O LangGraph permite parar o fluxo antes da revisão humana (`interrupt_before`) e retomar com a decisão do médico, guardando o estado da conversa. Também deixa os desvios explícitos: pergunta fora de escopo, paciente sem prontuário, busca sem resultado.

As regras de segurança são expressões regulares e listas. Um modelo pequeno não obedece ao prompt sempre, então a palavra proibida, os dados pessoais, o aviso legal e a fonte são garantidos no código, depois da resposta.

### Por que linha de comando

A interface é livre, e a CLI deixa o tempo no que importa para o desafio: orquestração, segurança e avaliação. Ela mostra o rascunho, as fontes e as regras acionadas na revisão humana, e o comando `/trace` mostra o log da última pergunta.

### Por que LangSmith com anonimização

O log JSONL próprio já registra origem, nós em ordem, tempo, tokens e decisão humana. O LangSmith mostra o mesmo conteúdo numa interface web navegável, e isso ajuda a explicar um atendimento. O problema é que os prompts carregam dados do prontuário, e o LangSmith é um serviço externo.

Criptografar o trace não resolveria, porque a interface mostraria só texto cifrado. A saída foi mascarar antes do envio. O `Client` do LangSmith aceita uma função `anonymizer`, e ela reaproveita as regex de `anonimizacao.py`, as mesmas do pré-processamento e do guardrail G4, junto com a lista de nomes do banco. A estrutura, os tempos e os tokens chegam completos.

![Árvore do Fluxo B no LangSmith](imagens/langsmith/02-arvore-fluxo-b.png)

*Print 2. Árvore do Fluxo B (atendimento do paciente 12) até a pausa na revisão: `agente_coletor`, `agente_exames`, `agente_alertas`, `agente_clinico` e `guardrail_saida`, com o tempo de cada um e 62 registros no total. À direita, a entrada do grafo com o `thread_id` e o `trace_id` que também estão no log local.*

![Chamada ao modelo ajustado com o nome mascarado](imagens/langsmith/03-chamada-llm.png)

*Print 3. Chamada ao modelo ajustado (`ChatOllama`, `assistente-medico-ft`) dentro do `agente_clinico`, depois dos passos do RAG. O prompt enviado traz `Paciente: [PACIENTE] (registro 12)`: o nome foi trocado antes do envio, e os dados clínicos continuam, então a árvore segue útil para depurar.*

O caminho padrão do LangChain (`LANGSMITH_TRACING=true`) envia tudo sem passar por essa função. Por isso o projeto usa uma variável própria e se recusa a iniciar se a padrão estiver ligada.

## Dificuldades

### Os dados tiveram de ser gerados duas vezes

A primeira geração tinha três problemas, e por causa deles o modelo v1 foi treinado de novo.

- Os 20 POPs saíram com o mesmo texto, assim como os 30 laudos e as 30 receitas. O prompt era igual para todos os documentos de cada tipo. No índice, 110 de 320 trechos eram duplicados, e na busca os POPs ocupavam o topo. Cada documento ganhou um tema próprio no catálogo, e um teste garante que nenhum prompt se repete.
- As receitas foram gravadas com texto de conversa do modelo ("Gerei a receita fictícia no formato JSON pedido... posso reformatar"). Agora o gerador só aceita JSON válido sem frases de conversa e refaz a chamada até três vezes.
- 256 dos 400 pares do MedQuAD e 56 das 80 perguntas sobre pacientes se perderam sem registro. Agora cada falha vai para `geracao.json` e a geração é retomável.

Havia ainda um proxy herdado do ambiente que limitava toda resposta do Claude a 512 tokens. O roteador caía no plano B em 47 casos, e mudar o limite no código não resolvia. O endereço da API passou a vir só do `.env`.

### O treino falhou antes de rodar

As duas primeiras tentativas pararam em erros de versão. O `warmup_ratio` não existia mais no `trl` 1.14.2. Depois, o treino em precisão mista fp16 encontrou gradientes em bfloat16, que a T4 não suporta (`NotImplementedError: "_amp_foreach_non_finite_check_and_unscale_cuda" not implemented for 'BFloat16'`). As correções foram `warmup_steps`, `dtype=` no lugar de `torch_dtype=`, parâmetros treináveis em fp32 e `fp16=False`. O treino ficou um pouco mais lento e correto. Desde então, a assinatura do `SFTConfig` é conferida na versão instalada antes de cada mudança.

No primeiro treino completo, a loss de validação teve um só ponto, porque `eval_steps` era 100 e o treino teve 70 passos. Na v2, com `eval_steps` 10, a curva tem 14 pontos. O `max_seq_len` subiu de 1.024 para 2.048, porque os exemplos com dados do paciente eram cortados justamente no fim, onde fica a linha `Fonte:`.

### Infraestrutura

O IP público muda a cada criação da instância, então `scripts/ec2.sh` consulta o IP atual a cada comando. A instância do primeiro treino foi encerrada antes de o modelo fundido ser salvo e, ao recriá-la, a instalação do primeiro boot falhou porque as atualizações automáticas do Ubuntu ocupavam o `apt` (`Could not get lock /var/lib/dpkg/lock-frontend`). O script de boot agora espera até 15 minutos pela liberação. Toda criação e destruição passou a usar um plano gravado em arquivo, para aplicar só o que o plano mostrou.

### Levar o modelo treinado para o Ollama

Três caminhos falharam: o `ollama create` não aceita `--quantize q4_K_M` nessa versão, a importação de safetensors exige MLX, e adaptadores LoRA não são mais suportados. O caminho que funcionou foi fundir o adapter, converter para GGUF com o `llama.cpp` e quantizar em Q4_K_M. Antes, foi preciso corrigir o `tokenizer_class` gravado pelo `transformers` 5, que o conversor não reconhecia. Na v1, o modelo treinado ficou em f16 e o base em Q4_K_M, e a comparação misturava compressão com treino; na v2 os dois estão em Q4_K_M.

### O modelo repetia a mesma expressão

Na primeira comparação, 22 das 67 respostas do modelo treinado repetiam a mesma expressão até o limite de 1.024 tokens, sem chegar à linha de fonte. O assistente também não definia limite de saída: um loop no uso real só pararia no fim da janela de contexto. Com `repeat_penalty` 1,15 e `repeat_last_n` 128, nenhuma das 22 repetiu. As opções foram centralizadas em `config.OLLAMA_OPCOES` e valem para o assistente, para a comparação e para o `Modelfile`. A comparação entre 1,10 e 1,15, com três sementes cada, deu empate.

### O primeiro modelo inventou uma fonte

Na v1, a pergunta "Qual o protocolo para dor torácica?" recebeu como fonte "PROT-001-001", que não existe. O modelo aprendeu o formato `Fonte:`, não o conteúdo. O protocolo de dor torácica não tinha nenhuma pergunta no dataset, porque a geração das perguntas dele falhou sem registro, e a busca o trazia só na posição 23, atrás dos 20 POPs repetidos. A regra G7 passou a montar o bloco de fontes a partir do que a busca recuperou, nunca do texto do modelo, e na nova geração todo documento tem perguntas. Com o índice sem trechos repetidos e o título em cada trecho, o protocolo de dor torácica vem na posição 1.

### Respostas do Claude vinham em blocos

Os modelos Claude 5 devolvem blocos de raciocínio junto com o texto. Os parsers de JSON recebiam uma lista e falhavam, e no RAG isso fazia o filtro cair no plano B, de modo que a pergunta nunca chegava ao modelo treinado. Uma subclasse de `ChatAnthropic` passou a manter só os blocos de texto e a tratar resposta cortada no limite de tokens como erro, para que um JSON pela metade seja pedido de novo.

### A busca falhava em perguntas de caso clínico

Perguntas que descrevem o caso com palavras do dia a dia ("fraqueza de um lado do corpo e fala enrolada") não achavam o protocolo com o termo técnico ("acidente vascular cerebral"). Em outras, a busca achava o protocolo e o filtro o descartava, porque lia só os primeiros 500 caracteres de cada trecho. As mudanças foram a reescrita da pergunta pelo Claude, protocolos na frente quando a pergunta não pede outro tipo de documento, o filtro lendo o trecho inteiro e a confiança pela melhor nota. No conjunto de 18 perguntas escrito antes dos ajustes, o protocolo certo passou a chegar ao modelo em 17 (antes, 11).

### Métricas que mediam a coisa errada

A primeira avaliação da busca deu recall de 1,0, mas as perguntas repetiam o título do protocolo. Foi criado o conjunto de perguntas de caso clínico, que deu 0,667. A taxa de "fonte válida" na comparação dos modelos também enganava: sem busca, o modelo só acerta se decorou o identificador. Foi criada a medida com o mesmo contexto da busca para os dois modelos (`avaliar_fonte_rag.py`), que mostra o que acontece no uso real. E o roteador acertou 130 de 130, um resultado otimista porque as perguntas e os rótulos foram escritos pela mesma pessoa.

### As regras de segurança tinham efeitos colaterais

A troca de "diagnóstico" por "hipótese clínica" estragava frases: "ECG não diagnóstico" virava "ECG não hipótese clínica", e "diagnóstica" passava sem troca. As trocas agora vão da mais específica para a mais geral, e um teste garante que nenhuma palavra com "diagn" sai. A regra de dose lia "172 mg" de uma glicemia em mg/dL como dose de remédio e mandava para revisão toda resposta com exame; a primeira correção deixava passar taxas de infusão, que continuam indo para revisão. Uma pergunta de conduta sem paciente não passava por revisão, porque o roteador a classificava como protocolo; a regra passou a ler também a pergunta. Os casos de teste das regras subiram de 29 para 38.

### Limites do modelo e do hardware

O modelo de 3B sugere condutas com erro clínico ("iniciar potássio" para potássio alto). A revisão humana é a proteção para isso, e o projeto não deve ser usado para sugerir conduta sem ela. As avaliações longas no Mac de 8 GB levam de 1 a 2 horas cada, e o Ollama não repete a mesma resposta com a mesma semente, então diferenças pequenas entre execuções precisam de várias sementes para serem lidas.
