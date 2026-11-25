# O QUE: informações úteis depois do apply.
# POR QUE: evitar procurar ID/IP no console da AWS.
# ABORDAGEM: o IP público MUDA a cada stop/start; depois do primeiro dia use `scripts/ec2.sh status`.
# IMPACTO: comandos prontos para conferir o boot, abrir o túnel e testar o Ollama.

output "instance_id" {
  value = aws_instance.ollama.id
}

output "ip_publico" {
  description = "Válido até o próximo stop/start."
  value       = aws_instance.ollama.public_ip
}

output "ami_usada" {
  value = "${data.aws_ami.deep_learning_base.id} (${data.aws_ami.deep_learning_base.name})"
}

output "ssh_liberado_para" {
  value = local.ssh_cidr
}

output "conferir_boot" {
  description = "O user_data leva alguns minutos (instala Ollama e baixa o modelo)."
  value       = "ssh -i ~/.ssh/fiap-gpu.pem ubuntu@${aws_instance.ollama.public_ip} 'test -f /var/lib/cloud/instance/ollama-pronto && ollama list || tail -n 20 /var/log/user-data.log'"
}

output "abrir_tunel" {
  value = "scripts/ec2.sh tunnel   # depois: curl -s http://localhost:11435/api/tags"
}
