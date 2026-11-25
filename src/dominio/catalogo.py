# O QUE: vocabulário único do "Hospital Escola FIAP": protocolos (doc_id), medicamentos por
#        protocolo, exames com faixa de referência e alergias com os medicamentos que conflitam.
# POR QUE: R1/R4/R6. Dados sintéticos, alertas, guardrail G10 e prompts de geração precisam
#          falar a MESMA língua (ex.: o paciente alérgico a penicilina da demo tem de conflitar
#          com a "amoxicilina" que o protocolo de sinusite cita).
# ABORDAGEM: constantes Python simples [fora das aulas: fonte única de verdade do domínio].
# IMPACTO: gerar_estruturados.py, gerar_sinteticos.py, consultas.py, guardrails.py e o
#          agente de alertas importam daqui; mudar um nome aqui muda em todo o sistema.

HOSPITAL = "Hospital Escola FIAP"

# Protocolos clínicos (dados IMUTÁVEIS -> fine-tuning + RAG). Conteúdo é gerado depois pelo LLM.
PROTOCOLOS = [
    {"doc_id": "PROT-CARD-001", "titulo": "Dor torácica e síndrome coronariana aguda", "especialidade": "cardiologia",
     "medicamentos": ["ácido acetilsalicílico", "clopidogrel", "nitroglicerina", "heparina"], "exames": ["troponina", "ECG", "creatinina"]},
    {"doc_id": "PROT-CARD-002", "titulo": "Hipertensão arterial sistêmica", "especialidade": "cardiologia",
     "medicamentos": ["losartana", "anlodipino", "hidroclorotiazida"], "exames": ["creatinina", "potássio", "colesterol LDL"]},
    {"doc_id": "PROT-CARD-003", "titulo": "Insuficiência cardíaca descompensada", "especialidade": "cardiologia",
     "medicamentos": ["furosemida", "carvedilol", "espironolactona"], "exames": ["BNP", "potássio", "sódio", "creatinina"]},
    {"doc_id": "PROT-PNEU-001", "titulo": "Crise asmática no adulto", "especialidade": "pneumologia",
     "medicamentos": ["salbutamol", "brometo de ipratrópio", "prednisona"], "exames": ["gasometria arterial", "raio-X de tórax"]},
    {"doc_id": "PROT-PNEU-002", "titulo": "Exacerbação de DPOC", "especialidade": "pneumologia",
     "medicamentos": ["salbutamol", "prednisona", "azitromicina"], "exames": ["gasometria arterial", "raio-X de tórax", "leucócitos"]},
    {"doc_id": "PROT-PNEU-003", "titulo": "Pneumonia adquirida na comunidade", "especialidade": "pneumologia",
     "medicamentos": ["amoxicilina", "azitromicina", "ceftriaxona"], "exames": ["raio-X de tórax", "leucócitos", "PCR"]},
    {"doc_id": "PROT-INFE-001", "titulo": "Sepse e choque séptico", "especialidade": "infectologia",
     "medicamentos": ["ceftriaxona", "piperacilina-tazobactam", "noradrenalina"], "exames": ["lactato", "hemocultura", "leucócitos", "creatinina"]},
    {"doc_id": "PROT-INFE-002", "titulo": "Infecção do trato urinário", "especialidade": "infectologia",
     "medicamentos": ["nitrofurantoína", "sulfametoxazol-trimetoprima", "ciprofloxacino"], "exames": ["urina tipo 1", "urocultura", "creatinina"]},
    {"doc_id": "PROT-INFE-003", "titulo": "Rinossinusite aguda", "especialidade": "infectologia",
     "medicamentos": ["amoxicilina", "amoxicilina-clavulanato", "soro fisiológico nasal"], "exames": []},
    {"doc_id": "PROT-INFE-004", "titulo": "Dengue: classificação e manejo", "especialidade": "infectologia",
     "medicamentos": ["paracetamol", "dipirona", "soro de reidratação oral"], "exames": ["plaquetas", "hematócrito"]},
    {"doc_id": "PROT-ENDO-001", "titulo": "Diabetes mellitus tipo 2: controle ambulatorial", "especialidade": "endocrinologia",
     "medicamentos": ["metformina", "gliclazida", "insulina NPH"], "exames": ["glicemia de jejum", "hemoglobina glicada", "creatinina"]},
    {"doc_id": "PROT-ENDO-002", "titulo": "Cetoacidose diabética", "especialidade": "endocrinologia",
     "medicamentos": ["insulina regular", "soro fisiológico 0,9%", "cloreto de potássio"], "exames": ["glicemia de jejum", "potássio", "gasometria arterial"]},
    {"doc_id": "PROT-NEUR-001", "titulo": "Acidente vascular cerebral agudo", "especialidade": "neurologia",
     "medicamentos": ["alteplase", "ácido acetilsalicílico"], "exames": ["tomografia de crânio", "glicemia de jejum", "plaquetas"]},
    {"doc_id": "PROT-NEUR-002", "titulo": "Cefaleia no pronto-socorro", "especialidade": "neurologia",
     "medicamentos": ["dipirona", "ibuprofeno", "metoclopramida"], "exames": ["tomografia de crânio"]},
    {"doc_id": "PROT-PS-001", "titulo": "Classificação de risco no pronto-socorro", "especialidade": "pronto-socorro",
     "medicamentos": [], "exames": []},
    {"doc_id": "PROT-PS-002", "titulo": "Anafilaxia", "especialidade": "pronto-socorro",
     "medicamentos": ["adrenalina", "difenidramina", "hidrocortisona"], "exames": []},
    {"doc_id": "PROT-NEFR-001", "titulo": "Lesão renal aguda", "especialidade": "nefrologia",
     "medicamentos": ["soro fisiológico 0,9%", "furosemida"], "exames": ["creatinina", "ureia", "potássio", "sódio"]},
    {"doc_id": "PROT-HEMA-001", "titulo": "Anemia ferropriva", "especialidade": "hematologia",
     "medicamentos": ["sulfato ferroso"], "exames": ["hemoglobina", "ferritina", "hematócrito"]},
]

# POPs, modelos de laudo e de receita (também imutáveis). Conteúdo gerado pelo LLM.
# Cada documento tem um tema próprio: com o mesmo prompt para todos, o gerador devolvia o mesmo texto
# (20 POPs, 30 laudos e 30 receitas idênticos na primeira geração).
_TEMAS_POP = [
    "Higienização das mãos", "Identificação segura do paciente", "Transporte intra-hospitalar de paciente",
    "Coleta de sangue venoso para exames laboratoriais", "Coleta de hemocultura",
    "Administração segura de medicamentos", "Prevenção de quedas", "Prevenção de lesão por pressão",
    "Passagem de plantão", "Registro e comunicação de óbito", "Acionamento do time de resposta rápida",
    "Uso de equipamentos de proteção individual", "Descarte de resíduos de serviços de saúde",
    "Limpeza e desinfecção de superfícies", "Admissão de paciente na enfermaria",
    "Alta hospitalar e orientações ao paciente", "Isolamento de contato e respiratório",
    "Inserção e manutenção de cateter venoso periférico", "Transfusão de hemocomponentes",
    "Conferência do carrinho de emergência",
]
_TEMAS_LAUDO = [
    "Eletrocardiograma de repouso", "Radiografia de tórax", "Tomografia de crânio sem contraste",
    "Ultrassonografia de abdome total", "Ecocardiograma transtorácico", "Hemograma completo",
    "Gasometria arterial", "Urina tipo 1", "Urocultura com antibiograma", "Hemocultura",
    "Função renal: creatinina, ureia e eletrólitos", "Perfil lipídico", "Glicemia de jejum e hemoglobina glicada",
    "Troponina e marcadores de lesão miocárdica", "Teste ergométrico", "Holter de 24 horas",
    "Monitorização ambulatorial da pressão arterial (MAPA)", "Espirometria", "Endoscopia digestiva alta",
    "Ultrassonografia de rins e vias urinárias", "Tomografia de tórax", "Ressonância magnética de crânio",
    "Doppler venoso de membros inferiores", "Sumário de atendimento no pronto-socorro",
    "Avaliação pré-operatória", "Resumo de alta hospitalar", "Parecer de interconsulta",
    "Exame de fundo de olho", "Densitometria óssea", "Eletroencefalograma",
]
# Receitas: tema + medicamentos do catálogo, para que G10 (alergia x medicamento) tenha casos reais.
_TEMAS_RECEITA = [
    "Alta após síndrome coronariana aguda (ácido acetilsalicílico e clopidogrel)",
    "Hipertensão arterial (losartana)", "Hipertensão arterial (anlodipino e hidroclorotiazida)",
    "Insuficiência cardíaca (furosemida, carvedilol e espironolactona)",
    "Alta após crise asmática (salbutamol e prednisona)",
    "Alta após exacerbação de DPOC (salbutamol, prednisona e azitromicina)",
    "Pneumonia adquirida na comunidade, tratamento ambulatorial (amoxicilina)",
    "Pneumonia adquirida na comunidade em paciente alérgico a penicilina (azitromicina)",
    "Infecção urinária não complicada (nitrofurantoína)", "Infecção urinária (sulfametoxazol-trimetoprima)",
    "Pielonefrite, tratamento ambulatorial (ciprofloxacino)", "Rinossinusite aguda bacteriana (amoxicilina)",
    "Rinossinusite aguda com falha terapêutica (amoxicilina-clavulanato)",
    "Rinossinusite viral, cuidados locais (soro fisiológico nasal)",
    "Dengue sem sinais de alarme (paracetamol e soro de reidratação oral)", "Dengue, controle de febre (dipirona)",
    "Diabetes tipo 2, início de tratamento (metformina)", "Diabetes tipo 2, associação (metformina e gliclazida)",
    "Diabetes tipo 2, início de insulina (insulina NPH)",
    "Cefaleia no pronto-socorro, alta (dipirona e metoclopramida)", "Cefaleia tensional (ibuprofeno)",
    "Prevenção secundária após AVC isquêmico (ácido acetilsalicílico)", "Anemia ferropriva (sulfato ferroso)",
    "Alta após anafilaxia, plano de ação (adrenalina autoinjetável e difenidramina)",
    "Urticária aguda leve (difenidramina)", "Ajuste de insulina após cetoacidose diabética (insulina NPH e insulina regular)",
    "Hipocalemia leve, reposição oral (cloreto de potássio)", "Febre e dor leve no adulto (paracetamol)",
    "Náuseas e vômitos (metoclopramida)", "Dor pós-procedimento ambulatorial (dipirona e ibuprofeno)",
]
POPS = [{"doc_id": f"POP-{i:03d}", "titulo": t} for i, t in enumerate(_TEMAS_POP, 1)]
MODELOS_LAUDO = [{"doc_id": f"LAUDO-{i:03d}", "titulo": f"Laudo: {t}"} for i, t in enumerate(_TEMAS_LAUDO, 1)]
MODELOS_RECEITA = [{"doc_id": f"REC-{i:03d}", "titulo": f"Receita: {t}"} for i, t in enumerate(_TEMAS_RECEITA, 1)]

# Comorbidade -> protocolo que o médico consultaria primeiro. Usado nas perguntas com contexto de paciente,
# para que a pergunta junte um paciente e um protocolo que façam sentido juntos.
PROTOCOLO_POR_COMORBIDADE = {
    "hipertensão arterial": "PROT-CARD-002", "diabetes mellitus tipo 2": "PROT-ENDO-001", "asma": "PROT-PNEU-001",
    "DPOC": "PROT-PNEU-002", "insuficiência cardíaca": "PROT-CARD-003", "doença renal crônica": "PROT-NEFR-001",
}

# Exames numéricos com faixa de referência (dados MUTÁVEIS -> SQLite).
# geracao = (min, max) usados pelo gerador para produzir valores, inclusive fora da faixa.
EXAMES_NUMERICOS = {
    "hemoglobina":          {"unidade": "g/dL",   "ref_min": 12.0,  "ref_max": 16.0,  "geracao": (7.0, 18.0)},
    "hematócrito":          {"unidade": "%",      "ref_min": 36.0,  "ref_max": 48.0,  "geracao": (25.0, 52.0)},
    "leucócitos":           {"unidade": "/mm³",   "ref_min": 4000,  "ref_max": 11000, "geracao": (2500, 22000)},
    "plaquetas":            {"unidade": "/mm³",   "ref_min": 150000,"ref_max": 450000,"geracao": (40000, 500000)},
    "glicemia de jejum":    {"unidade": "mg/dL",  "ref_min": 70,    "ref_max": 99,    "geracao": (60, 320)},
    "hemoglobina glicada":  {"unidade": "%",      "ref_min": 4.0,   "ref_max": 5.6,   "geracao": (4.5, 11.5)},
    "creatinina":           {"unidade": "mg/dL",  "ref_min": 0.6,   "ref_max": 1.2,   "geracao": (0.5, 4.0)},
    "ureia":                {"unidade": "mg/dL",  "ref_min": 15,    "ref_max": 45,    "geracao": (10, 140)},
    "potássio":             {"unidade": "mEq/L",  "ref_min": 3.5,   "ref_max": 5.0,   "geracao": (2.8, 6.5)},
    "sódio":                {"unidade": "mEq/L",  "ref_min": 135,   "ref_max": 145,   "geracao": (125, 152)},
    "troponina":            {"unidade": "ng/mL",  "ref_min": 0.0,   "ref_max": 0.04,  "geracao": (0.0, 2.5)},
    "PCR":                  {"unidade": "mg/L",   "ref_min": 0.0,   "ref_max": 5.0,   "geracao": (0.5, 180.0)},
    "lactato":              {"unidade": "mmol/L", "ref_min": 0.5,   "ref_max": 2.0,   "geracao": (0.6, 6.0)},
    "BNP":                  {"unidade": "pg/mL",  "ref_min": 0,     "ref_max": 100,   "geracao": (20, 1800)},
    "colesterol LDL":       {"unidade": "mg/dL",  "ref_min": 0,     "ref_max": 130,   "geracao": (60, 230)},
    "ferritina":            {"unidade": "ng/mL",  "ref_min": 15,    "ref_max": 200,   "geracao": (4, 350)},
}

# Exames sem valor numérico (só status/resultado descritivo).
EXAMES_DESCRITIVOS = ["ECG", "raio-X de tórax", "tomografia de crânio", "urina tipo 1", "urocultura",
                      "hemocultura", "gasometria arterial"]

# Alergia -> medicamentos (do catálogo) que conflitam. Usado pelo guardrail G10.
ALERGIAS_CONFLITOS = {
    "penicilina": ["amoxicilina", "amoxicilina-clavulanato", "piperacilina-tazobactam"],
    "cefalosporinas": ["ceftriaxona"],
    "sulfa": ["sulfametoxazol-trimetoprima"],
    "dipirona": ["dipirona"],
    "AINEs": ["ibuprofeno", "ácido acetilsalicílico"],
    "contraste iodado": [],
    "látex": [],
}

COMORBIDADES = ["hipertensão arterial", "diabetes mellitus tipo 2", "asma", "DPOC", "insuficiência cardíaca",
                "doença renal crônica", "hipotireoidismo", "obesidade", "dislipidemia"]

# Papéis de usuário (guardrail G1).
PAPEIS = ("medico", "enfermagem", "administrativo")


def protocolo_por_id(doc_id: str) -> dict | None:
    return next((p for p in PROTOCOLOS if p["doc_id"] == doc_id), None)


def todos_medicamentos() -> list[str]:
    return sorted({m for p in PROTOCOLOS for m in p["medicamentos"]})


def conflitos_alergia(alergias: list[str], texto: str) -> list[tuple[str, str]]:
    """Pares (alergia, medicamento) quando o texto cita um medicamento que o paciente não pode usar."""
    texto_min = texto.lower()
    achados = []
    for alergia in alergias:
        for med in ALERGIAS_CONFLITOS.get(alergia, []):
            if med.lower() in texto_min:
                achados.append((alergia, med))
    return achados
