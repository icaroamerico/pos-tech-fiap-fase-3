-- O QUE: esquema do banco relacional de prontuários e registros (dados MUTÁVEIS).
-- POR QUE: R4 ("consultas em base de dados estruturadas, como prontuários e registros").
-- ABORDAGEM: SQLite (arquivo único, sem servidor); PII fica SÓ na tabela pacientes e nunca sai em consultas.py.
-- IMPACTO: seed.py cria/popula; consultas.py e os agentes do Fluxo B leem e gravam alertas.

DROP TABLE IF EXISTS alertas;
DROP TABLE IF EXISTS condutas;
DROP TABLE IF EXISTS internacoes;
DROP TABLE IF EXISTS alergias;
DROP TABLE IF EXISTS medicacoes;
DROP TABLE IF EXISTS exames;
DROP TABLE IF EXISTS pacientes;
DROP TABLE IF EXISTS usuarios;

CREATE TABLE pacientes (
    id INTEGER PRIMARY KEY,
    nome TEXT NOT NULL,            -- PII
    cpf TEXT NOT NULL,             -- PII
    rg TEXT,                       -- PII
    telefone TEXT,                 -- PII
    email TEXT,                    -- PII
    endereco TEXT,                 -- PII
    cep TEXT,                      -- PII
    cartao_sus TEXT,               -- PII
    data_nascimento TEXT NOT NULL,
    sexo TEXT CHECK (sexo IN ('F', 'M')),
    comorbidades TEXT              -- separadas por ';'
);

CREATE TABLE exames (
    id INTEGER PRIMARY KEY,
    paciente_id INTEGER NOT NULL REFERENCES pacientes(id),
    tipo TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('pendente', 'realizado')),
    data_solicitacao TEXT NOT NULL,
    data_resultado TEXT,
    valor REAL,
    unidade TEXT,
    ref_min REAL,
    ref_max REAL,
    resultado_texto TEXT
);

CREATE TABLE medicacoes (
    id INTEGER PRIMARY KEY,
    paciente_id INTEGER NOT NULL REFERENCES pacientes(id),
    medicamento TEXT NOT NULL,
    dose TEXT,
    frequencia TEXT,
    inicio TEXT
);

CREATE TABLE alergias (
    id INTEGER PRIMARY KEY,
    paciente_id INTEGER NOT NULL REFERENCES pacientes(id),
    alergia TEXT NOT NULL,
    gravidade TEXT
);

CREATE TABLE internacoes (
    id INTEGER PRIMARY KEY,
    paciente_id INTEGER NOT NULL REFERENCES pacientes(id),
    motivo TEXT,
    setor TEXT,
    data_entrada TEXT,
    data_alta TEXT
);

CREATE TABLE usuarios (
    id INTEGER PRIMARY KEY,
    nome TEXT NOT NULL,
    papel TEXT NOT NULL CHECK (papel IN ('medico', 'enfermagem', 'administrativo'))
);

-- Gravadas pelo Fluxo B (agente_alertas), independentes da revisão humana.
CREATE TABLE alertas (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    paciente_id INTEGER NOT NULL REFERENCES pacientes(id),
    tipo TEXT NOT NULL,            -- exame_pendente | valor_alterado | alergia
    severidade TEXT NOT NULL,      -- baixa | media | alta
    mensagem TEXT NOT NULL,
    criado_em TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'aberto',
    trace_id TEXT
);

-- Conduta aprovada/editada/rejeitada na revisão humana (G9).
CREATE TABLE condutas (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    paciente_id INTEGER REFERENCES pacientes(id),
    trace_id TEXT,
    sugestao TEXT,
    decisao TEXT NOT NULL CHECK (decisao IN ('aprovar', 'editar', 'rejeitar')),
    texto_final TEXT,
    revisor_id INTEGER REFERENCES usuarios(id),
    motivo TEXT,
    criado_em TEXT NOT NULL
);
