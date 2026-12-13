#!/usr/bin/env bash
# One-time setup of the EC2 VM (Ubuntu 22.04/24.04): Docker, Jenkins, Kaggle CLI.
# Run:  bash scripts/ec2_setup.sh
set -euo pipefail

echo "== swap (helps on 4 GB machines) =="
if ! swapon --show | grep -q swapfile; then
  sudo fallocate -l 4G /swapfile && sudo chmod 600 /swapfile
  sudo mkswap /swapfile && sudo swapon /swapfile
  echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
fi

echo "== packages =="
sudo apt-get update
sudo apt-get install -y docker.io git curl python3 python3-pip fontconfig openjdk-21-jre

echo "== Jenkins (LTS) =="
sudo mkdir -p /etc/apt/keyrings
sudo wget -q -O /etc/apt/keyrings/jenkins-keyring.asc https://pkg.jenkins.io/debian-stable/jenkins.io-2026.key
echo "deb [signed-by=/etc/apt/keyrings/jenkins-keyring.asc] https://pkg.jenkins.io/debian-stable binary/" \
  | sudo tee /etc/apt/sources.list.d/jenkins.list > /dev/null
sudo apt-get update
sudo apt-get install -y jenkins

echo "== Kaggle CLI (system-wide, so the jenkins user has it) =="
sudo pip3 install --upgrade kaggle 2>/dev/null || sudo pip3 install --upgrade --break-system-packages kaggle
kaggle --version || true

echo "== let Jenkins and ubuntu use Docker =="
sudo usermod -aG docker jenkins
sudo usermod -aG docker "$USER"
sudo systemctl enable --now docker
sudo systemctl restart jenkins

echo
echo "Done. Jenkins: http://$(curl -s -m 3 ifconfig.me || echo '<ec2-ip>'):8080"
echo "Initial admin password:"
sudo cat /var/lib/jenkins/secrets/initialAdminPassword
echo "Log out and back in once so 'docker' works without sudo."
