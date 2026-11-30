#!/usr/bin/env bash
# One-time setup of the GPU machine (Debian 13): NVIDIA driver, nvcc, CUDA
# runtime and CUPTI headers. Needs a reboot afterwards to load the driver.
# Usage: GPU_USER=<user> GPU_IP=<ip> ./scripts/remote-setup.sh
set -euo pipefail

GPU_HOST="${GPU_USER:?set GPU_USER}@${GPU_IP:?set GPU_IP}"
CUDA_VERSION="${CUDA_VERSION:-13-4}"

ssh "$GPU_HOST" bash -s <<EOF
set -euo pipefail
cd /tmp
curl -fsSLO https://developer.download.nvidia.com/compute/cuda/repos/debian13/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt-get update
sudo apt-get install -y \
    linux-image-cloud-amd64 \
    linux-headers-cloud-amd64 \
    nvidia-open \
    cuda-nvcc-$CUDA_VERSION \
    cuda-cudart-dev-$CUDA_VERSION \
    cuda-cupti-dev-$CUDA_VERSION
EOF

echo "Done. Reboot the machine: ssh $GPU_HOST sudo reboot"
