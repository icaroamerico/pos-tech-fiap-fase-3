# O QUE: parâmetros da infraestrutura (região, tipo da instância, disco, modelo do Ollama...).
# POR QUE: concentrar as escolhas da seção 0.5 do plano num só lugar.
# ABORDAGEM: valores padrão = decisões já tomadas; sobrescreva via terraform.tfvars se precisar.
# IMPACTO: main.tf e user_data usam estas variáveis.

variable "regiao" {
  description = "Região AWS: us-east-2 (Ohio), onde estão a cota de GPU aprovada (8 vCPU) e a key pair fiap-gpu. Em us-east-1 a cota é 0."
  type        = string
  default     = "us-east-2"
}

variable "tipo_instancia" {
  description = "g4dn.xlarge = 4 vCPU, 16 GB RAM, GPU NVIDIA T4 16 GB (~US$0,53/h ligada)."
  type        = string
  default     = "g4dn.xlarge"
}

variable "disco_gb" {
  description = "Disco gp3: 75 GB da AMI + ~40 GB para o treino (modelo fp16, merged, PyTorch, modelos do Ollama)."
  type        = number
  default     = 115
}

variable "nome_key_pair" {
  description = "Key pair JÁ EXISTENTE na AWS (a chave privada fica em ~/.ssh/fiap-gpu.pem no Mac)."
  type        = string
  default     = "fiap-gpu"
}

variable "nome_instancia" {
  description = "Tag Name. O scripts/ec2.sh encontra a instância por ela."
  type        = string
  default     = "fiap-ollama"
}

variable "ssh_cidr" {
  description = "CIDR liberado para SSH. Vazio = detecta o IP público atual do Mac (checkip.amazonaws.com)."
  type        = string
  default     = ""
}

variable "modelo_ollama" {
  description = "Modelo base baixado no primeiro boot (decisão 1 do plano)."
  type        = string
  default     = "llama3.2:3b"
}

variable "minutos_ociosa_para_parar" {
  description = "Alarme do CloudWatch para a instância após N minutos com CPU < 5% (rede de segurança de custo)."
  type        = number
  default     = 60
}
