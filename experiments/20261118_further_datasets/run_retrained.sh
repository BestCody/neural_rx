#!/usr/bin/env bash
# The retrained eight-iteration Large NRX on both further datasets (GPU 0) and, as a check of this path, the released
# one (GPU 1), which must reproduce the stored errors exactly:  ./run_retrained.sh  (tmux session further_k8)
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-$HOME/miniforge3/envs/neural_rx/bin/python}
mkdir -p logs
tmux new-session -d -s further_k8 "
  ( for d in v2 seed86; do $PY -u evaluate_retrained.py --dataset \$d --gpu 0 > logs/retrained_\$d.log 2>&1 || echo \"\$d retrained failed\"; done ) &
  ( for d in v2 seed86; do $PY -u evaluate_retrained.py --dataset \$d --gpu 1 --released > logs/check_\$d.log 2>&1 || echo \"\$d check failed\"; done ) &
  wait"
echo "started tmux session further_k8"
