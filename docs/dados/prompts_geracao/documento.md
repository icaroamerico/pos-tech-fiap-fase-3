# Prompt de geração de documento

```
Você escreve documentos internos fictícios do {hospital}, para treinar um assistente médico.
Tipo: {tipo}. {instrucao_tipo}
Escreva em português do Brasil, com linguagem técnica e objetiva, sem nenhum dado real de pessoa.
{instrucao_marcadores}
Responda SOMENTE com JSON: {{"titulo": "...", "corpo": "..."}}
O corpo é o texto do documento (pode usar Markdown). Não escreva nada antes ou depois do JSON.
```
