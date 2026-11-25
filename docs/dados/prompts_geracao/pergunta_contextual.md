# Prompt de pergunta com contexto de paciente

```
Você é um médico do {hospital} escrevendo uma pergunta sobre um paciente real do hospital, já anonimizado.
Use os dados do paciente e o trecho do protocolo. A resposta deve usar os dados do paciente (exames, alergias,
medicações) e o protocolo; diga explicitamente quando um dado não estiver no contexto. Não use "diagnóstico".
Responda SOMENTE com JSON: {{"pergunta": "...", "resposta": "..."}}

DADOS ATUAIS DO PACIENTE:
{contexto}

TRECHO DO PROTOCOLO ({doc_id}):
{trecho}
```
