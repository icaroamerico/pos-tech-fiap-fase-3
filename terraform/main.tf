# O QUE: provisiona o servidor do LLM: EC2 com GPU T4 + security group (só SSH do seu IP)
#        + alarme que desliga a instância ociosa. O Ollama é instalado no primeiro boot.
# POR QUE: o treino QLoRA precisa de GPU NVIDIA (CUDA), que o Mac não tem; a mesma instância serviu
#          o Ollama nos testes (o Mac de 8 GB era lento para as avaliações longas).
# ABORDAGEM: Terraform (infraestrutura como código). Cria e destrói; o liga/desliga do dia a dia
#            continua no scripts/ec2.sh (AWS CLI). A porta 11434 do Ollama NUNCA é aberta:
#            o acesso é por túnel SSH (scripts/ec2.sh tunnel).
# IMPACTO: depois do apply, config.OLLAMA_BASE_URL (localhost:11435 via túnel) passa a responder.
#
# Uso (dentro desta pasta):
#   terraform init      # baixa providers (não cria nada)
#   terraform plan      # mostra o que seria criado (não cria nada)
#   terraform apply     # CRIA os recursos e começa a cobrar
#   terraform destroy   # fim do projeto: apaga instância, disco, security group e alarme

# --- Dados lidos (nada é criado aqui) ---

data "aws_vpc" "padrao" {
  default = true
}

data "aws_key_pair" "fiap" {
  key_name = var.nome_key_pair
}

# AMI com driver NVIDIA + CUDA, sem PyTorch (instalado num venv só para o treino).
data "aws_ami" "deep_learning_base" {
  most_recent = true
  owners      = ["amazon"]

  filter {
    name   = "name"
    values = ["Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 22.04)*"]
  }

  filter {
    name   = "state"
    values = ["available"]
  }

  filter {
    name   = "architecture"
    values = ["x86_64"]
  }
}

# IP público atual do Mac, para liberar o SSH só para ele.
data "http" "meu_ip" {
  url = "https://checkip.amazonaws.com"
}

data "aws_region" "atual" {}

locals {
  ssh_cidr = var.ssh_cidr != "" ? var.ssh_cidr : "${chomp(data.http.meu_ip.response_body)}/32"
}

# --- Rede: só SSH de entrada ---

resource "aws_security_group" "ollama" {
  name        = "fiap-ollama-sg"
  description = "SSH apenas do IP do desenvolvedor; Ollama acessado por tunel SSH"
  vpc_id      = data.aws_vpc.padrao.id

  ingress {
    description = "SSH do Mac do desenvolvedor"
    from_port   = 22
    to_port     = 22
    protocol    = "tcp"
    cidr_blocks = [local.ssh_cidr]
  }

  egress {
    description = "Saida liberada (apt, ollama.com, Hugging Face)"
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }

  tags = {
    Name = "fiap-ollama-sg"
  }
}

# --- Instância com GPU ---

resource "aws_instance" "ollama" {
  ami                    = data.aws_ami.deep_learning_base.id
  instance_type          = var.tipo_instancia
  key_name               = data.aws_key_pair.fiap.key_name
  vpc_security_group_ids = [aws_security_group.ollama.id]

  user_data = templatefile("${path.module}/user_data.sh.tftpl", {
    modelo_ollama = var.modelo_ollama
  })

  root_block_device {
    volume_size           = var.disco_gb
    volume_type           = "gp3"
    encrypted             = true
    delete_on_termination = true
  }

  # IMDSv2 obrigatório (boa prática de segurança da AWS).
  metadata_options {
    http_tokens = "required"
  }

  tags = {
    Name = var.nome_instancia
  }

  lifecycle {
    # Sem isto, uma AMI nova publicada pela AWS (ou editar o user_data) faria o
    # Terraform DESTRUIR e recriar a instância, apagando modelos e treino.
    ignore_changes = [ami, user_data]
  }
}

# --- Custo: para a instância esquecida ligada ---

resource "aws_cloudwatch_metric_alarm" "parar_ociosa" {
  alarm_name          = "${var.nome_instancia}-ociosa"
  alarm_description   = "Para a instancia apos ${var.minutos_ociosa_para_parar} min com CPU < 5%"
  namespace           = "AWS/EC2"
  metric_name         = "CPUUtilization"
  statistic           = "Average"
  period              = 300
  evaluation_periods  = ceil(var.minutos_ociosa_para_parar / 5)
  threshold           = 5
  comparison_operator = "LessThanThreshold"
  treat_missing_data  = "notBreaching"

  dimensions = {
    InstanceId = aws_instance.ollama.id
  }

  alarm_actions = ["arn:aws:automate:${data.aws_region.atual.region}:ec2:stop"]
}
