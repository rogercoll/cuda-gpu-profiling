#!/usr/bin/env bash
# Build the agent locally, copy it and the test apps to the GPU machine,
# compile the test apps there and run them at the same time with the agent
# injected. Ctrl-C stops them all.
# Usage: [APPS="pipeline inference"] [ITERATIONS=-1] GPU_USER=<user> GPU_IP=<ip> ./scripts/remote-test.sh
set -euo pipefail

GPU_HOST="${GPU_USER:?set GPU_USER}@${GPU_IP:?set GPU_IP}"
REMOTE_DIR="${REMOTE_DIR:-cudaprofiling}"
# Per app; a negative count runs forever
ITERATIONS="${ITERATIONS:-5}"
# Test apps to run at the same time: any of vecadd, pipeline, inference
APPS="${APPS:-pipeline}"

cd "$(dirname "$0")/.."

cargo build
# The profiler refuses a producer that fires the probe from more than one place
[ "$(readelf -n target/debug/libcudaprofiling.so | grep -c 'Name: event')" = 1 ]
# Upload next to the old files and move them into place below: a new inode
# per deploy, so running processes keep their file and the profiler's USDT
# cache (keyed by inode) never returns stale probe offsets.
ssh "$GPU_HOST" mkdir -p "$REMOTE_DIR/.upload"
scp -q target/debug/libcudaprofiling.so testapp/*.cu "$GPU_HOST:$REMOTE_DIR/.upload/"

# Apps that exit normally after ITERATIONS run the agent's atexit flush.
RUN=$(cat <<EOF
set -euo pipefail
cd $REMOTE_DIR
mv .upload/* .
/usr/local/cuda/bin/nvcc -o vecadd vecadd.cu
/usr/local/cuda/bin/nvcc -O2 -o pipeline pipeline.cu
/usr/local/cuda/bin/nvcc -O2 -o inference inference.cu
export CUDAPROFILING_LOG=${CUDAPROFILING_LOG:-info}
export LD_LIBRARY_PATH=/usr/local/cuda/lib64
export CUDA_INJECTION64_PATH=\$PWD/libcudaprofiling.so
# Stop the apps when this script ends (Ctrl-C, disconnect or error)
trap 'pkill -P \$\$' EXIT
for app in $APPS; do
  ./\$app $ITERATIONS 2>&1 | sed "s/^/[\$app] /" &
done
wait
EOF
)

# -t: a terminal, so Ctrl-C reaches the remote script and its trap runs
ssh -t "$GPU_HOST" "bash -c $(printf %q "$RUN")"
