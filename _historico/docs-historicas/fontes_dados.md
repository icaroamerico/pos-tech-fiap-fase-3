# Fontes de dados

## Dados gerados (sintéticos)

Gerados com Claude Haiku 5.5 (`claude-haiku-5-5`), papel `geracao` de `src/llm/fabrica_llm.py`. Dezessete protocolos vêm da primeira geração (2026-11-23) e tiveram o final conferido; o `PROT-PNEU-003`, os POPs, os laudos, as receitas, todas as perguntas e a tradução foram gerados de novo em 2026-11-25. O número de chamadas, os tokens, o gasto estimado e cada falha ficam em `analise/relatorios/geracao.json`.

| Conjunto | Gerador | Quantidade | Observação |
|---|---|---|---|
| Documentos internos | Claude Haiku + marcadores de PII preenchidos com `Faker("pt_BR")` (seed 42) | 18 protocolos, 20 POPs, 30 modelos de laudo, 30 modelos de receita | cada documento tem um tema próprio, listado em `prompts_geracao/instrucoes_por_tipo.md` |
| Perguntas e respostas sobre os documentos | Claude Haiku | 340 pares (10 por protocolo, 2 por POP, laudo e receita) | todo documento tem pares |
| Perguntas com contexto de paciente | Claude Haiku, dados de `data/hospital.db` sem PII | 50 pares (um por paciente) | o protocolo de cada pergunta segue a comorbidade do paciente quando há correspondência |
| Pacientes, exames, medicações, alergias, internações | `src/data_prep/gerar_estruturados.py` (Python, sem LLM, seed 42) | 50 pacientes, 179 exames | |

Gasto total estimado da geração: US$ 0,53 (preço de referência do Haiku 5.5: US$ 0,10 por milhão de tokens de entrada e US$ 0,50 de saída).

PII inserida de propósito nos laudos e receitas: 480 valores (60 de cada tipo: nome, CPF, RG, cartão SUS, telefone, e-mail, CEP e endereço). Depois da anonimização: 0 (`analise/relatorios/anonimizacao.json`).

Prompts usados: `docs/dados/prompts_geracao/`.

## Dataset externo

| Item | Valor |
|---|---|
| Nome | MedQuAD (Medical Question Answering Dataset) |
| Repositório | https://github.com/abachaa/MedQuAD |
| Commit clonado | `577bd37b96c02d1833b2c9eed2de9f96964e96cb` (2023-10-17) |
| Licença | Creative Commons Attribution 4.0 International (CC BY 4.0), `LICENSE.txt` do repositório |
| Pastas usadas | `5_NIDDK_QA`, `6_NINDS_QA`, `8_NHLBI_QA_XML`, `9_CDC_QA` (foco clínico próximo ao catálogo) |
| Pares disponíveis nessas pastas | 3.109 |
| Amostra (seed 42) | 400 pares, em `data/processed/medquad_en.jsonl`. O id leva o número da pasta (ex.: `medquad-8-0000089-6`), porque o mesmo id de documento se repete entre pastas |
| Tradução PT-BR | Claude Haiku, lotes de 5 pares casados pelo id; 400 de 400 traduzidos, em `data/processed/medquad_pt.jsonl` |
| Fonte mantida | campo `url` de cada documento do MedQuAD, citado como `Fonte:` e usado como `doc_id` no índice `vectorstore_medquad/` |

O clone fica em `data/raw/MedQuAD/` (ignorado pelo git).

## Do bruto ao dataset de treino

| Etapa | Entrada | Saída |
|---|---|---|
| Curadoria (`analise/relatorios/curadoria.json`) | 790 pares (390 gerados + 400 MedQuAD) | 666 pares. Removidos: 39 curtos (< 8 palavras), 83 longos (> 400 palavras), 2 com o termo proibido depois da troca |
| Split 80/10/10 por tipo (seed 42) | 666 | treino 532, validação 67, teste 67 |
| Amostra versionada | treino | `data/amostras/amostra_treino.jsonl` (100 linhas) |

Os exemplos de teste são perguntas novas sobre documentos que também aparecem no treino (33 de 35 exemplos de teste fora do MedQuAD). O teste mede se o modelo responde perguntas inéditas sobre o conteúdo do hospital, que é o objetivo do fine-tuning; não mede generalização para documentos que ele nunca viu.
