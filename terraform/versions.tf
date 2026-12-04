# O QUE: versões do Terraform e dos providers.
# POR QUE: reprodutibilidade (R9); o .terraform.lock.hcl gerado no init fixa as versões exatas.
# ABORDAGEM: infraestrutura como código para a instância com GPU na AWS.
# IMPACTO: `terraform init` baixa sempre as mesmas versões dos providers.

terraform {
  required_version = ">= 1.6"

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 6.0"
    }
    http = {
      source  = "hashicorp/http"
      version = "~> 3.4"
    }
  }
}

provider "aws" {
  region = var.regiao

  default_tags {
    tags = {
      Projeto    = "pos-tech-fiap-fase-3"
      Gerenciado = "terraform"
    }
  }
}
