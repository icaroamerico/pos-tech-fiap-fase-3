#!/usr/bin/env bash
# O QUE: liga, conecta (túnel), mostra o status e desliga a instância EC2 que serve o Ollama.
# POR QUE: o LLM (base e fine-tuned) roda numa GPU T4 no EC2; o Mac de 8 GB era lento demais.
# ABORDAGEM: [fora das aulas: AWS CLI + túnel SSH]. O Ollama escuta só em 127.0.0.1 na instância;
#            o acesso é sempre por túnel (a porta 11434 nunca é aberta no security group).
# IMPACTO: config.OLLAMA_BASE_URL (http://localhost:11435) passa a responder; todo ChatOllama
#          do projeto usa esse endereço. Desligar ao fim evita custo (~US$0,53/h ligado).
#
# Uso: scripts/ec2.sh {start|tunnel|status|stop|ssh|ip|rsync}
set -euo pipefail

RAIZ="$(cd "$(dirname "$0")/.." && pwd)"
[ -f "$RAIZ/.env" ] && set -a && . "$RAIZ/.env" && set +a

KEY="${EC2_KEY:-$HOME/.ssh/fiap-gpu.pem}"
KEY="${KEY/#\~/$HOME}"
TAG="${EC2_TAG_NAME:-fiap-ollama}"
PORTA_LOCAL="${EC2_LOCAL_PORT:-11435}"

instance_id() {
  aws ec2 describe-instances \
    --filters "Name=tag:Name,Values=$TAG" "Name=instance-state-name,Values=pending,running,stopping,stopped" \
    --query "Reservations[].Instances[].InstanceId" --output text
}

ip_publico() {
  aws ec2 describe-instances --instance-ids "$1" \
    --query "Reservations[].Instances[].PublicIpAddress" --output text
}

ID="$(instance_id)"
[ -z "$ID" ] && { echo "Nenhuma instância com tag Name=$TAG."; exit 1; }

case "${1:-status}" in
  start)
    aws ec2 start-instances --instance-ids "$ID" >/dev/null
    echo "Ligando $ID..."
    aws ec2 wait instance-running --instance-ids "$ID"
    echo "Rodando. IP: $(ip_publico "$ID")"
    ;;
  tunnel)
    IP="$(ip_publico "$ID")"
    [ "$IP" = "None" ] && { echo "Instância sem IP (desligada?). Rode: scripts/ec2.sh start"; exit 1; }
    ssh -i "$KEY" -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30 \
      -f -N -L "$PORTA_LOCAL:localhost:11434" "ubuntu@$IP"
    echo "Túnel aberto: http://localhost:$PORTA_LOCAL -> Ollama do EC2 ($IP)"
    ;;
  ssh)
    shift
    ssh -i "$KEY" -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30 "ubuntu@$(ip_publico "$ID")" "$@"
    ;;
  ip)
    ip_publico "$ID"
    ;;
  rsync)
    # scripts/ec2.sh rsync <origem> <destino>; use REMOTO: para o lado da instância (ex.: REMOTO:~/pasta/)
    shift
    IP="$(ip_publico "$ID")"
    rsync -az -e "ssh -i $KEY -o StrictHostKeyChecking=accept-new" "${1/#REMOTO:/ubuntu@$IP:}" "${2/#REMOTO:/ubuntu@$IP:}"
    ;;
  status)
    aws ec2 describe-instances --instance-ids "$ID" \
      --query "Reservations[].Instances[].[InstanceId,InstanceType,State.Name,PublicIpAddress]" --output table
    pgrep -f "$PORTA_LOCAL:localhost:11434" >/dev/null && echo "Túnel: aberto" || echo "Túnel: fechado"
    ;;
  stop)
    pkill -f "$PORTA_LOCAL:localhost:11434" 2>/dev/null || true
    aws ec2 stop-instances --instance-ids "$ID" >/dev/null
    echo "Túnel fechado. Desligando $ID (o disco continua cobrando ~US\$0,08/GB/mês)."
    ;;
  *)
    echo "Uso: $0 {start|tunnel|status|stop|ssh|ip|rsync}"; exit 1
    ;;
esac
