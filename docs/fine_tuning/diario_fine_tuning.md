# Diário do fine-tuning

Uma linha por execução do `notebooks/ec2/treino_qlora.ipynb`. Erros entram com o texto exato da mensagem. Serve de insumo para a seção de dificuldades do relatório técnico. A tabela fica no fim do arquivo porque `notebooks/02_treino_ec2.ipynb` acrescenta uma linha a cada execução. A cópia executada de cada rodada fica em `analise/relatorios/<execucao>/notebook_treino.ipynb`; as rodadas anteriores à v2 foram para `_historico/relatorios/<execucao>/`.

## Por que houve um segundo treino (v2)

O dataset da v1 tinha três problemas, descritos em `docs/documentos-entregaveis/05-decisoes-e-dificuldades.md` (seção "Os dados tiveram de ser gerados duas vezes"). POPs, laudos e receitas saíram com texto idêntico. As receitas tinham texto de conversa do modelo. E 256 dos 400 pares do MedQuAD tinham se perdido. Os dados foram gerados de novo e o treino foi refeito com estas mudanças:

- `max_seq_len` de 1024 para 2048, porque exemplos com contexto de paciente eram cortados antes da linha `Fonte:`;
- `eval_steps` de 100 para 10, para a curva de validação ter pontos;
- saída em `models/<execucao>/`, para um retreino não apagar o anterior;
- merge pulado no modo teste, para economizar disco no EC2.

## Execuções

| Data | Execução | Ambiente | Dataset (treino/val/teste) | MODO_TESTE | Hiperparâmetros alterados | Tempo de treino | Pico VRAM (GB) | eval_loss final | Resultado |
|---|---|---|---|---|---|---|---|---|---|
| 2026-11-23 | v1 (tentativa) | EC2 g4dn.xlarge | 282/35/35 | True | — | — | — | — | falhou: `warmup_ratio` não existe no `SFTConfig` do `trl` 1.14.2. Trocado por `warmup_steps` |
| 2026-11-23 | v1 (tentativa) | EC2 g4dn.xlarge | 282/35/35 | True | `fp16=True` | — | — | — | falhou: `NotImplementedError: "_amp_foreach_non_finite_check_and_unscale_cuda" not implemented for 'BFloat16'`. Mudanças: `dtype=` no lugar de `torch_dtype=`, parâmetros treináveis em fp32 e `fp16=False` |
| 2026-11-23 | v1 teste | EC2 g4dn.xlarge | 20 exemplos | True | `max_steps=10` | 454.0 s | 4.84 | 1.8097 | concluída |
| 2026-11-23 | v1 completo | EC2 g4dn.xlarge | 282/35/35 | False | lr 2e-4, 2 épocas, batch 2 × acumulação 4, `max_seq_len` 1024, `eval_steps` 100 | 2962.1 s | 4.86 | 1.3620 | concluída. Um só ponto de `eval_loss` (70 steps < `eval_steps`). Perplexidade no teste: base 9,759; fine-tuned 4,716 |
| 2026-11-25 | v2-teste | EC2 g4dn.xlarge | 20 exemplos (os 20 primeiros do treino, todos com contexto de paciente) | True | `max_seq_len` 2048, `eval_steps` 5, `max_steps` 10 | 914.8 s | 6.34 | 1.6506 | concluída. `eval_loss` 1,7209 (step 5) → 1,6506 (step 10). Nenhum exemplo acima de 2048 tokens (mediana 1591, máximo 1707). Perplexidade no teste (67): base 8,732; fine-tuned 7,35 |
| 2026-11-25 | v2 | EC2 g4dn.xlarge | 532/67/67 | False | lr 2e-4, 2 épocas, batch 2 × acumulação 4, `max_seq_len` 2048, `eval_steps` 10 | 8581.7 s | 6.5 | 1.4854 | concluída. 134 steps e 14 pontos de `eval_loss`: 1,9662 (step 10) → 1,4854 (fim), estável desde o step 100 (1,4874). Nenhum exemplo acima de 2048 tokens (mediana 597, máximo 1760). Perplexidade no teste (67): base 8,732; fine-tuned 4,356 |
