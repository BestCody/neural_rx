#!/usr/bin/env bash
# The retrained eight-iteration Large NRX on the further dataset (GPU 0) and, as a check of this path, the released
# one (GPU 1), which must reproduce the stored errors exactly:  ./run_retrained.sh  (tmux session further_k8)
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-$HOME/miniforge3/envs/neural_rx/bin/python}
mkdir -p logs
tmux new-session -d -s further_k8 "
  ( $PY -u evaluate_retrained.py --gpu 0 > logs/retrained_v2.log 2>&1 || echo \"retrained failed\" ) &
  ( $PY -u evaluate_retrained.py --gpu 1 --released > logs/check_v2.log 2>&1 || echo \"check failed\" ) &
  wait"
echo "started tmux session further_k8"
