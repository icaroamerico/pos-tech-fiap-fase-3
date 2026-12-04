# Principais desafios e como foram contornados

Este documento lista os problemas mais relevantes encontrados na construção do assistente e a decisão tomada em cada um. Os números vêm dos arquivos de `analise/relatorios/` (geração, curadoria, anonimização, treino, RAG e avaliação) e dos atendimentos de teste em `analise/logs/exemplos/`.

## 1. Gerar dados com o Claude Sonnet 5.5 falhava

Na primeira geração, o Sonnet 5.5 voltava sem texto: os tokens de saída acabavam no raciocínio interno. A causa principal era outra: um proxy herdado do ambiente limitava toda saída do Claude a 512 tokens (item 8).

Com o proxy fora do caminho, uma chamada de teste do Sonnet com limite de 2048 tokens gerou 3.776 caracteres de texto e mesmo assim parou no limite (`stop_reason: max_tokens`). Um POP completo passa de 2048 tokens.

O papel de geração ficou com o Haiku 5.5 e limite de 8000 tokens. Ele gera os documentos inteiros (um POP de 5.514 caracteres em 12,7 s) e custa menos. A geração completa custou cerca de US$ 0,53.

## 2. Respostas do Claude vinham em blocos, não em texto

Os modelos Claude 5 devolvem blocos `thinking` junto com o texto. Parsers de JSON recebiam uma lista e falhavam. No RAG, isso fazia o filtro de relevância cair no fallback e a pergunta nunca chegar ao modelo fine-tuned.

A solução foi uma subclasse de `ChatAnthropic` que mantém só os blocos de texto. Ela também transforma uma resposta cortada no limite de tokens em erro, para que um JSON pela metade nunca siga adiante: a chamada é refeita.

## 3. Modelo fine-tuned inventou uma fonte

No primeiro modelo treinado, a pergunta "Qual o protocolo para dor torácica?" recebeu como fonte "PROT-001-001", um identificador que não existe. O formato `Fonte:` foi aprendido; o conteúdo, não.

Havia duas causas. O protocolo de dor torácica não tinha nenhuma pergunta no dataset, porque a geração das perguntas dele falhou sem deixar registro (item 15). E a busca não trazia esse protocolo entre os primeiros trechos (item 6).

O guardrail G7 monta o bloco de fontes a partir do que a busca recuperou, nunca do texto do modelo. Sem fonte recuperada, a resposta vira "Não há base suficiente". Na regeneração dos dados, todo documento passou a ter perguntas.

O segundo modelo ainda erra a fonte quando recebe a pergunta direto, sem busca: citou `PROT-PS-001`, que existe, mas é o protocolo de classificação de risco no pronto-socorro, não o de dor torácica. Pelo assistente, a mesma pergunta saiu com a fonte certa (`PROT-CARD-001`), porque o G7 montou o bloco de fontes a partir do protocolo que a busca recuperou.

## 4. Treino falhou por tipos de precisão

O treino falhou três vezes antes de rodar. Primeiro, o `warmup_ratio` não existia mais no `trl` instalado. Depois, o AMP em fp16 esbarrou em gradientes em bf16 (`NotImplementedError: "_amp_foreach_non_finite_check_and_unscale_cuda" not implemented for 'BFloat16'`). A T4 não tem bf16 nativo.

Foram feitas três mudanças: `warmup_steps` no lugar de `warmup_ratio`, `dtype=` no lugar de `torch_dtype=`, e `fp16=False`. O último desliga a mixed precision. A base já está em 4 bits, então o treino segue correto e um pouco mais lento. A causa exata do bf16 não foi isolada.

Para os argumentos do `SFTConfig`, a assinatura foi lida na versão instalada antes de cada mudança.

## 5. Ollama não importa safetensors nem LoRA nesta versão

Três caminhos falharam: `--quantize q4_K_M` não é aceito pelo `ollama create`, o import de safetensors exige MLX e adaptadores LoRA não são mais suportados.

O caminho que funcionou foi converter o modelo fundido para GGUF com o `llama.cpp`. Antes, foi preciso corrigir o `tokenizer_class` no `merged/`: o `transformers` 5 grava `TokenizersBackend`, que o conversor não conhece.

No primeiro modelo, o fine-tuned ficou em f16 e o base em Q4_K_M. A comparação entre os dois misturava quantização e treino. No segundo treino, o GGUF passou pelo `llama-quantize` para Q4_K_M, a mesma quantização do `llama3.2:3b` do Ollama; o `ollama show` confirma Q4_K_M nos dois modelos. Todo o processo está em `scripts/converter_gguf.sh`.

Num teste de import, o `ollama create` respondeu `invalid model name`. O caminho relativo do `FROM` é resolvido a partir da pasta do Modelfile; como o arquivo não existia ali, o Ollama tratou o texto como nome de modelo. O script gera o Modelfile com o caminho absoluto do GGUF.

## 6. Recuperação do RAG falhava em perguntas curtas

A pergunta "Qual o protocolo para dor torácica?" não trazia o protocolo certo: ele aparecia na posição 23. As posições 3 a 22 eram os 20 POPs, que tinham o mesmo texto (item 13).

Duas mudanças resolveram esse caso. O índice descarta trechos repetidos, e todo trecho começa com o título do documento. Antes, só o primeiro trecho de cada documento dizia de que assunto ele tratava. Com o corpus novo, o protocolo de dor torácica vem na posição 1.

Perguntas escritas como cenário clínico, sem o nome do protocolo, ainda falham em um terço dos casos (recall@6 de 0,667). Restringir a busca aos protocolos subiria esse valor para 0,778, mas quebraria as perguntas sobre POPs, laudos e receitas. Essa restrição não foi aplicada.

Com o filtro de relevância e a busca expandida do assistente, 9 das 36 perguntas de cenário clínico terminaram sem nenhum trecho, e o assistente responderia "Não há base suficiente".

As falhas tinham duas causas. Na maioria, o protocolo certo nem chegava à busca: a pergunta descreve o caso com palavras do dia a dia ("fraqueza de um lado do corpo e fala enrolada") e o protocolo usa o termo técnico ("acidente vascular cerebral"). Nas demais, a busca trazia o protocolo certo, às vezes em 1º lugar, e o filtro de relevância o descartava, porque lia só os primeiros 500 caracteres de cada trecho (em média, os trechos têm 794).

Foram feitas quatro mudanças:
- antes de buscar, o Claude reescreve a pergunta em termos clínicos, e a busca usa a pergunta original e a reescrita, intercaladas;
- em perguntas que não pedem POP, laudo, receita ou medicamento, os protocolos vêm na frente dos outros documentos;
- o filtro lê o trecho inteiro;
- a confiança passou a ser a melhor nota do filtro, e não a média dos trechos relevantes.

Para medir sem viés, um conjunto separado de 18 perguntas (`data/avaliacao/perguntas_rag_holdout.jsonl`) foi escrito antes dos ajustes e não foi usado em nenhuma escolha. Nele, as perguntas com contexto passaram de 15 para 18, e o protocolo certo passou a chegar ao modelo em 17 de 18 (antes, 11). No conjunto de 36 usado nos ajustes, foram 35 com contexto e o protocolo certo em 33. As 18 perguntas foram escritas pelo autor do projeto e não passaram por revisão médica; o conjunto é pequeno, e o resultado vale como indicação, não como medida final.

## 7. Métrica de recall estava inflada

A primeira avaliação do RAG deu recall 1,0. As perguntas usadas eram derivadas dos títulos dos protocolos, que têm alta sobreposição com o texto.

A avaliação agora tem dois conjuntos. O de títulos continua dando recall@6 de 1,0 (MRR 0,986) e serve como limite superior. O de cenários clínicos (`data/avaliacao/perguntas_rag.jsonl`, 36 perguntas) dava recall@6 de 0,667 (MRR 0,51). Com a busca atual, sem a reescrita da pergunta (que chama o Claude), dá 0,778 (MRR 0,646); com a reescrita, a medida está no item 6. As perguntas foram escritas pelo autor do projeto e não passaram por revisão de médico.

## 8. Proxy no shell reduzia a saída do modelo

Um proxy herdado do ambiente limitava a saída do Claude a 512 tokens. O roteador caía no fallback em 47 casos, e alterar o limite no código não resolvia, porque o proxy é que impunha o teto.

Agora o endereço da API e a chave vêm só do `.env` e são passados ao cliente explicitamente; uma variável do shell não redireciona mais as chamadas. Uma chamada de teste com a variável do proxy ainda definida foi para a API oficial e gerou 2.745 tokens de saída até o fim (`end_turn`).

Como o proxy também estava ativo na primeira geração de dados, os documentos, as perguntas e a tradução foram gerados de novo.

## 9. Acurácia do roteador parece alta demais

O roteador acertou 130 de 130. Os rótulos foram criados pelo mesmo autor do prompt de classificação, e cerca de 96 das perguntas seguem oito modelos de frase. O resultado é otimista.

Antes de citar o número, é preciso revisar os rótulos e testar com perguntas escritas por outra pessoa.

## 10. Métrica de citação de fonte não mede o que deveria

A taxa de fonte válida compara a fonte citada com o doc_id do próprio exemplo de teste, sem contexto recuperado. O modelo só acerta se lembrar o identificador do treino. Num atendimento real, a fonte vem do RAG e é conferida pelo G7.

No segundo modelo, a taxa foi de 0,209 no fine-tuned e 0,224 no base na primeira comparação, sem penalidade de repetição, e de 0,239 e 0,224 com a penalidade (item 19). Nos dois casos, os intervalos de confiança se sobrepõem.

Por isso foi criada uma segunda medida (`src/avaliacao/avaliar_fonte_rag.py`). As 36 perguntas de cenário clínico passam pela busca do assistente, e os dois modelos recebem o mesmo contexto. Das 27 perguntas que terminaram com contexto, o protocolo esperado estava nele em 21. O fine-tuned citou o protocolo esperado nessas 21 vezes; o base, em 19. Nenhum dos dois citou fonte fora do contexto. Com 27 perguntas, a diferença entre os modelos não é conclusiva.

Depois das mudanças na busca (item 6), o modelo também passou a receber só os trechos com nota até 2 pontos abaixo da melhor. Antes, recebia até quatro trechos relevantes, às vezes de protocolos diferentes, e às vezes citava o vizinho: numa pergunta sobre sepse, com os protocolos de sepse e de pneumonia no contexto, citou o de pneumonia.

No conjunto separado de 18 perguntas, o fine-tuned passou a citar o protocolo certo em 17 (antes, 11) e o base em 14 (antes, 10). No conjunto de ajuste, foram 32 e 29 de 36. Nenhum dos dois citou documento fora do contexto.

O G7 também passou a olhar o corpo do texto, e não só a linha "Fonte:". Se o modelo cita no texto um documento que a busca não trouxe, a resposta vai para revisão humana. Nas respostas das duas medições, isso não aconteceu nenhuma vez.

## 11. Curva de loss sem pontos de validação

O primeiro treino completo avaliou só no fim, porque `eval_steps` estava em 100 e o treino teve 70 passos. A curva de `eval_loss` ficou com um único ponto.

No segundo treino, `eval_steps` passou para 10 e a curva tem 14 pontos. O `eval_loss` cai de 1,966 (passo 10) para 1,487 (passo 100) e fica nesse valor até o fim (1,485 no passo 134). O loss de treino continua caindo (1,28 no último registro). Como a validação não sobe, não há sinal de overfitting nas duas épocas.

O `eval_loss` da v1 (1,362) e o da v2 (1,485) não podem ser comparados: o conjunto de validação mudou junto com os dados.

## 12. Instância com IP variável e custo contínuo

O IP público muda a cada parada e início, e a instância cobra enquanto está ligada.

`scripts/ec2.sh` consulta o IP na AWS a cada comando (`start`, `tunnel`, `ssh`, `rsync`, `stop`). Um alarme do CloudWatch para a instância depois de 1 h com CPU abaixo de 5%. O disco continua cobrando com a instância parada.

## 13. Documentos sintéticos saíram idênticos

Na primeira geração, os 20 POPs tinham o mesmo texto, assim como os 30 laudos e as 30 receitas (os laudos e as receitas só diferiam nos dados pessoais falsos). O prompt era o mesmo para todos os documentos de cada tipo, sem tema.

O efeito apareceu em três lugares. No índice, 110 de 320 trechos eram duplicados. Na busca, os POPs ocupavam o topo dos resultados. No treino, a mesma pergunta aparecia com fontes diferentes.

Cada POP, laudo e receita ganhou um tema próprio no catálogo (`src/dominio/catalogo.py`). As receitas usam os medicamentos dos protocolos, o que também dá casos reais para o guardrail de alergia (G10). Um teste garante que nenhum prompt de documento se repete.

## 14. Texto de conversa do modelo foi gravado como documento

Quando a resposta não era JSON válido, o gerador gravava a resposta inteira como corpo do documento. As 30 receitas ficaram com o JSON cru seguido de "Gerei a receita fictícia no formato JSON pedido… posso reformatar". Um protocolo terminava com "Posso convertê-lo para JSON se precisar".

Agora o gerador só aceita JSON válido e confere o corpo: tamanho mínimo e nenhuma frase de conversa. Resposta reprovada é pedida de novo até três vezes; se ainda falhar, o documento não é gravado e a falha vai para o relatório.

## 15. Perdas na geração sem registro

Na primeira geração, 256 dos 400 pares do MedQuAD e 56 das 80 perguntas com contexto de paciente se perderam. As falhas ficavam só na memória do processo. Os ids do MedQuAD também se repetiam entre pastas (22 colisões na amostra), o que podia trocar pares na tradução.

O id passou a incluir a pasta de origem, e a tradução casa cada par pelo id. Um lote com erro é refeito item a item. Chamadas, tokens, gasto estimado e cada falha ficam em `analise/relatorios/geracao.json`. Na nova geração, os 400 pares foram traduzidos.

As perguntas com contexto passaram a ser 50, uma por paciente do banco (antes o número pedido era 80, maior que o banco). O protocolo de cada pergunta segue a comorbidade do paciente quando há correspondência.

## 16. Limite de taxa da API na tradução

A tradução roda com seis chamadas simultâneas. Na primeira passada, 10 dos 400 pares falharam com erro 429 (limite de tokens por minuto da organização).

A geração é retomável: o que já existe não é pago de novo. Uma segunda execução, com uma chamada por vez, traduziu os 10 pares restantes.

## 17. Exemplos maiores que o limite de tokens do treino

Com `max_seq_len` de 1024, os exemplos com dados do paciente e trechos do protocolo eram cortados. O corte cai no fim da resposta, justamente onde fica a linha `Fonte:`. Um exemplo de treino tinha 1.337 tokens.

O pico de VRAM com 1024 foi de 4,86 GB, de 15 GB disponíveis. O limite subiu para 2048, e o notebook passou a contar quantos exemplos passam dele.

No segundo treino, nenhum exemplo passou de 2048 tokens (mediana 597, máximo 1.760) e o pico de VRAM foi de 6,5 GB. O treino levou 8.582 s (2 h 23 min), contra 2.962 s no primeiro: o treino tem quase o dobro de exemplos (532 contra 282), as sequências podem ser duas vezes maiores e a validação roda a cada 10 passos.

## 18. A instância do primeiro treino foi encerrada

A instância usada no primeiro treino foi encerrada (terminate) pelo autor em 2026-11-24, e com ela foram apagados o `merged/` e o GGUF. O adapter LoRA estava salvo no Mac, mas os dados de treino mudaram, então o modelo seria treinado de novo de qualquer forma.

A instância foi recriada pelo Terraform. No primeiro boot, a instalação falhou: o `apt-get` encontrou o lock do dpkg ocupado pelas atualizações automáticas do Ubuntu (`Could not get lock /var/lib/dpkg/lock-frontend`), e o script parou ali. O `user_data` agora espera o lock por até 15 minutos.

## 19. Modelo fine-tuned repete a mesma expressão até o limite

Na comparação com o modelo base, 22 das 67 respostas do segundo modelo pararam no limite de 1.024 tokens repetindo a mesma expressão: "a ureia cleva, a ureia cleva…", "cefepime, cefepime…". Essas respostas terminam sem a linha `Fonte:`. Por isso a taxa de `Fonte:` do fine-tuned (0,672) ficou abaixo da do base (0,821), embora as 45 respostas que terminaram tenham a linha. O base cortou 3 respostas.

A repetição foi mais comum sem contexto: 20 das 52 perguntas sem contexto, contra 2 das 15 com contexto. Pelo assistente, com os trechos da busca no prompt, as quatro respostas testadas tiveram de 121 a 369 tokens, sem repetição, mas quatro casos são poucos para garantir que o problema não aparece.

As 22 perguntas foram geradas de novo com a mesma semente, uma vez com as opções da comparação e outra com penalidade de repetição (`repeat_penalty` 1,15, `repeat_last_n` 128). Sem a penalidade, 15 voltaram a repetir; com ela, nenhuma, e as 22 terminaram com `Fonte:`. O detalhe está em `analise/relatorios/v2/diagnostico_repeticao.json`.

A penalidade tira a repetição, mas não corrige o conteúdo: algumas respostas continuaram erradas.

O assistente também não definia limite de saída nem penalidade ao chamar o modelo: um loop no uso real só pararia no fim da janela de contexto. As opções agora ficam num só lugar (`config.OLLAMA_OPCOES`: `num_predict` 1024, `repeat_penalty` 1,15, `repeat_last_n` 128) e valem para o assistente, para a comparação e para o Modelfile. Um teste confere que o Modelfile e o script de conversão usam os mesmos valores.

A comparação foi refeita com essas opções nos dois modelos. Nenhuma resposta parou no limite, e as 67 do fine-tuned têm `Fonte:`. Em relação à primeira comparação, sem penalidade, o BLEU do fine-tuned foi de 5,32 para 15,68 e o F1 de 0,273 para 0,314; o base foi de 3,06 para 3,77 e de 0,214 para 0,243. BLEU, F1, taxa de `Fonte:` e palavra proibida passaram a ter intervalos de confiança separados entre os dois modelos.

A penalidade parece ter custo. Nas 45 respostas que já terminavam sem ela, o F1 médio do fine-tuned caiu de 0,372 para 0,324 nesta execução. O ganho geral vem das 22 respostas que entravam em loop (F1 de 0,069 para 0,294). As duas comparações rodaram sem semente fixa, e parte da diferença pode ser variação entre execuções.

Para checar, a penalidade 1,10 foi comparada com a 1,15 no fine-tuned, nas 67 perguntas, com três sementes cada. Ficaram empatadas: F1 0,327 contra 0,318, BLEU 16,6 contra 15,4, entre 0 e 1 resposta cortada por execução nas duas. A 1,15 foi mantida. O Ollama não repete a mesma resposta com a mesma semente (duas chamadas iguais divergiram por volta do 70º token), por isso a comparação usou a média de três sementes.

## 20. Rascunhos de conduta com erro clínico

Nos atendimentos de teste, o modelo sugeriu "iniciar potássio" para um paciente com potássio acima da referência (5,54 mEq/L) e escreveu "troponina - repor". No teste, a revisão humana foi aprovada automaticamente, sem leitura, e por isso os textos chegaram à resposta final.

Na nova execução, já com a penalidade de repetição, esses dois trechos não apareceram, mas outro erro sim: "Potássio elevado e troponina aumentada indicam hipertensão arterial não controlada".

Toda sugestão de conduta passa por revisão humana antes de chegar ao usuário. Um revisor real recusaria esses rascunhos. O modelo de 3B não serve para sugerir conduta sem essa revisão.

## 21. Guardrails trocavam o sentido e deixavam passar a palavra proibida

O G5 troca "diagnóstico" por "hipótese clínica". Na resposta sobre dor torácica, "se o ECG inicial for não diagnóstico" virou "se o ECG inicial for não hipótese clínica", e o sentido se perdeu. Ao testar a regra, apareceu um problema maior: "diagnóstica" e "diagnósticas" eram detectadas, mas nenhuma troca as cobria, e a palavra chegava ao usuário. "Diagnosticado" virava "avaliar clinicamente".

As trocas agora vão da mais específica para a mais geral: "não diagnóstico" vira "inconclusivo", "investigação diagnóstica" vira "investigação clínica", "diagnosticado" vira "identificado". Uma última troca pega qualquer forma que sobrar, e um teste garante que nenhuma palavra com "diagn" sai do guardrail.

O G6 leu o "172 mg" de uma glicemia de 172 mg/dL como dose de medicamento, e toda resposta que citava um valor em mg/dL ia para revisão humana. Agora uma unidade seguida de "/dL" ou "/L" é tratada como resultado de exame, assim como "mL/min" (clearance). A primeira versão da correção também ignorava "/min" e "/24 h" em qualquer unidade, o que deixaria passar sem revisão uma dose do próprio protocolo de dor torácica ("nitroglicerina: iniciar com 10 a 20 mcg/min"). Foi corrigida: taxas de infusão e doses por peso ("10 mcg/min", "125 mL/h", "15 mg/kg", "20 mEq/h") continuam indo para revisão. Na dúvida, a regra prefere a revisão a mais.

Os casos de teste dos guardrails passaram de 29 para 38, e os 38 passam.

## 22. Pergunta de conduta sem paciente não passava pela revisão

"Qual a conduta inicial para dor torácica com suspeita de síndrome coronariana aguda?" não cita paciente, então o roteador a classifica como pergunta de protocolo. A revisão humana só era exigida para a intenção "conduta" ou quando a resposta tinha dose. Uma sugestão de conduta podia chegar ao médico sem revisão.

O G6 passou a ler também a pergunta. Se ela pede conduta ("conduta", "tratamento", "tratar", "prescrever", "o que fazer") e houve fonte recuperada, a resposta vai para revisão, com ou sem paciente. A aprovação fica registrada na tabela de condutas sem número de paciente. No teste real, a pergunta acima pausou para revisão com o motivo "pergunta pede conduta".

O efeito colateral é que toda pergunta de protocolo com essas palavras também pausa, inclusive as feitas pela enfermagem, e só um médico pode aprovar.
