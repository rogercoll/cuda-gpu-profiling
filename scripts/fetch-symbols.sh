#!/usr/bin/env bash
# Copy the binaries that ran on the GPU machine (vecadd, libc, libcuda,
# libcupti) and the local agent build into one folder, to load their symbols
# into a profile viewer (e.g. eprofiler-tui's Executables tab).
# Usage: GPU_USER=<user> GPU_IP=<ip> ./scripts/fetch-symbols.sh
set -euo pipefail

GPU_HOST="${GPU_USER:?set GPU_USER}@${GPU_IP:?set GPU_IP}"
REMOTE_DIR="${REMOTE_DIR:-cudaprofiling}"
SYMBOLS_DIR="${SYMBOLS_DIR:-symbols}"

cd "$(dirname "$0")/.."
mkdir -p "$SYMBOLS_DIR"

# Resolve symlinks on the VM to the real files the process mapped
mapfile -t files < <(ssh "$GPU_HOST" bash -s <<EOF
readlink -f "\$HOME/$REMOTE_DIR/vecadd"
readlink -f /lib/x86_64-linux-gnu/libc.so.6
readlink -f /usr/lib/x86_64-linux-gnu/libcuda.so.1
readlink -f /usr/local/cuda/extras/CUPTI/lib64/libcupti.so.13
EOF
)

for f in "${files[@]}"; do
  [ -n "$f" ] && scp -q "$GPU_HOST:$f" "$SYMBOLS_DIR/"
done
# Same file remote-test.sh copied to the VM
cp target/debug/libcudaprofiling.so "$SYMBOLS_DIR/"

ls -l "$SYMBOLS_DIR"
