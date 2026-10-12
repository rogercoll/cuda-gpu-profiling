#!/usr/bin/env bash
# Copy the OTel eBPF profiler collector (built beforehand with
# `make otelcol-ebpf-profiler` in PROFILER_DIR) and its config to the GPU
# machine and run it there. The VM's OTLP port is tunneled back to this
# machine, so the collector's export reaches a receiver listening locally on
# 127.0.0.1:$OTLP_PORT.
# Usage: GPU_USER=<user> GPU_IP=<ip> ./scripts/remote-profiler.sh
set -euo pipefail

GPU_HOST="${GPU_USER:?set GPU_USER}@${GPU_IP:?set GPU_IP}"
REMOTE_DIR="${REMOTE_DIR:-cudaprofiling}"
PROFILER_DIR="${PROFILER_DIR:-../opentelemetry-ebpf-profiler}"
OTLP_PORT="${OTLP_PORT:-4317}"

cd "$(dirname "$0")/.."

ssh "$GPU_HOST" mkdir -p "$REMOTE_DIR"
scp -q "$PROFILER_DIR/otelcol-ebpf-profiler" \
  "$PROFILER_DIR/cmd/otelcol-ebpf-profiler/cuda.example.yaml" \
  "$GPU_HOST:$REMOTE_DIR/"

# -R: connections to OTLP_PORT on the VM are forwarded to this machine.
# -t: allocate a terminal, so sudo can prompt and Ctrl-C stops the collector.
ssh -t -R "$OTLP_PORT:127.0.0.1:$OTLP_PORT" "$GPU_HOST" \
  "cd $REMOTE_DIR && sudo ./otelcol-ebpf-profiler --config cuda.example.yaml --feature-gates=+service.profilesSupport"
