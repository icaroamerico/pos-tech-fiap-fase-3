# O QUE: gera PII FALSA brasileira (nome, CPF, RG, telefone, e-mail, CEP, endereço, cartão SUS)
#        em formatos padronizados.
# POR QUE: R1 (anonimização). Para medir a anonimização é preciso inserir PII de propósito e
#          saber exatamente quanta foi inserida (contagem "antes" exata).
# ABORDAGEM: Faker("pt_BR") com seed fixa [fora das aulas: gerador de dados falsos brasileiros].
#            Os formatos são fixados aqui porque a Faker mistura vários (ex.: "Vereda X, 12"),
#            o que tornaria a regex de detecção imprevisível.
# IMPACTO: usado por gerar_estruturados.py (pacientes.csv) e para preencher os marcadores
#          {NOME}, {CPF}... que o Claude escreve nos laudos/receitas (gerar_sinteticos.py).

import random

from faker import Faker

TIPOS_LOGRADOURO = ["Rua", "Avenida", "Travessa", "Alameda", "Praça", "Estrada"]
DDDS = ["11", "21", "31", "41", "48", "51", "61", "71", "81", "85"]


class GeradorPII:
    """Gerador determinístico (mesma seed -> mesmos dados)."""

    def __init__(self, seed: int = 42):
        self.fake = Faker("pt_BR")
        self.fake.seed_instance(seed)
        self.rng = random.Random(seed)

    def nome(self) -> str:
        return f"{self.fake.first_name()} {self.fake.last_name()} {self.fake.last_name()}"

    def cpf(self) -> str:
        return self.fake.cpf()  # 000.000.000-00

    def rg(self) -> str:
        d = [self.rng.randint(0, 9) for _ in range(9)]
        return f"{d[0]}{d[1]}.{d[2]}{d[3]}{d[4]}.{d[5]}{d[6]}{d[7]}-{d[8]}"  # 00.000.000-0

    def telefone(self) -> str:
        celular = self.rng.random() < 0.7
        corpo = f"9{self.rng.randint(1000, 9999)}" if celular else f"{self.rng.randint(2000, 5999)}"
        return f"({self.rng.choice(DDDS)}) {corpo}-{self.rng.randint(0, 9999):04d}"

    def email(self) -> str:
        return self.fake.email()

    def cep(self) -> str:
        return f"{self.rng.randint(10000, 99999)}-{self.rng.randint(0, 999):03d}"

    def endereco(self) -> str:
        return f"{self.rng.choice(TIPOS_LOGRADOURO)} {self.fake.last_name()}, nº {self.rng.randint(1, 3999)}"

    def cartao_sus(self) -> str:
        n = "".join(str(self.rng.randint(0, 9)) for _ in range(15))
        return f"{n[:3]} {n[3:7]} {n[7:11]} {n[11:]}"

    # Marcadores que o LLM escreve nos textos -> função que preenche.
    def preencher(self, marcador: str) -> str:
        return {
            "NOME": self.nome, "CPF": self.cpf, "RG": self.rg, "TELEFONE": self.telefone,
            "EMAIL": self.email, "CEP": self.cep, "ENDERECO": self.endereco, "CARTAO_SUS": self.cartao_sus,
        }[marcador]()
