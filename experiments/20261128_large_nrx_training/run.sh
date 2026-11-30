#!/usr/bin/env bash
# The Large NRX retrained with eight iterations on our training sequences: ./run.sh start | status | stop
# Per configuration in CONFIGS (default: 16-QAM, QPSK, 64-QAM), in its own tmux session on both GPUs: train.py,
# which ends by itself and is resumed from its last checkpoint if it stopped for another reason (up to 3 times),
# then evaluate.sh <config> (the test sequences), if it exists.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
PY=${PY:-$HOME/miniforge3/envs/neural_rx/bin/python}
CONFIGS=${CONFIGS:-"nrx_large.cfg nrx_large_qpsk.cfg nrx_large_64qam.cfg"}
export CUDA_MPS_PIPE_DIRECTORY=$ROOT/.mps/pipe CUDA_MPS_LOG_DIRECTORY=$ROOT/.mps/log
mps_running() {
  local pid
  pid=$(cat "$CUDA_MPS_PIPE_DIRECTORY/nvidia-cuda-mps-control.pid" 2>/dev/null) && kill -0 "$pid" 2>/dev/null
}
finished() { [ -f "$HERE/results/${1%.cfg}/finished.json" ]; }
case "${1:-status}" in
  start)
    for other in neural_rx_training pilot_memory_training no_teacher_training modulations large_nrx; do
      tmux has-session -t "=$other" 2>/dev/null && { echo "$other is running and uses both GPUs"; exit 1; }
    done
    mkdir -p "$HERE/logs"
    tmux new-session -d -s large_nrx "'$HERE/run.sh' pipeline >> '$HERE/logs/pipeline.log' 2>&1"
    echo "started tmux session large_nrx" ;;
  pipeline)
    mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
    if command -v nvidia-cuda-mps-control > /dev/null && ! mps_running; then
      for stale in control control_lock control_privileged nvidia-cuda-mps-control.pid; do   # left by a reboot
        rm -f "${CUDA_MPS_PIPE_DIRECTORY:?}/${stale:?}"
      done
      nvidia-cuda-mps-control -d
    fi
    for c in $CONFIGS; do
      label=${c%.cfg}
      mkdir -p "$HERE/logs/$label"
      for attempt in 1 2 3 4; do
        finished "$c" && break
        echo "$(date -u +%FT%TZ) training $c, attempt $attempt"
        # its own process group, so that train.py's Ctrl-C at the end reaches only the training's processes
        (cd "$ROOT" && setsid --wait "$PY" -u "$HERE/train.py" --config "$c" >> "$HERE/logs/$label/train.log" 2>&1) || true
      done
      finished "$c" || { echo "$(date -u +%FT%TZ) training of $c did not finish"; continue; }
      if [ -x "$HERE/evaluate.sh" ]; then
        echo "$(date -u +%FT%TZ) evaluating $c"
        "$HERE/evaluate.sh" "$c" >> "$HERE/logs/$label/evaluate.log" 2>&1 || echo "evaluation of $c did not finish"
      else
        echo "no evaluate.sh yet; evaluate $c later"
      fi
    done
    mps_running && echo quit | nvidia-cuda-mps-control || true
    echo "$(date -u +%FT%TZ) done" ;;
  stop)
    tmux has-session -t =large_nrx 2>/dev/null || { echo "not running"; exit 0; }
    for pid in $(pgrep -f "$HERE/train.py"); do kill -INT -- "-$pid" 2>/dev/null || true; done   # its process group
    for _ in $(seq 120); do pgrep -f "$HERE/train.py" > /dev/null || break; sleep 1; done
    tmux kill-session -t =large_nrx 2>/dev/null || true
    pkill -f "$HERE/evaluate" || true
    mps_running && echo quit | nvidia-cuda-mps-control || true
    echo "stopped" ;;
  status)
    tmux has-session -t =large_nrx 2>/dev/null && echo "running" || echo "not running"
    tail -n 3 "$HERE/logs/pipeline.log" 2>/dev/null || true
    for c in $CONFIGS; do
      label=${c%.cfg}
      progress=$ROOT/models/${label}_k8_20261128/progress.json
      [ -f "$progress" ] && "$PY" -c "import json; r=json.load(open('$progress')); print('$label', 'update', r['update'], 'loss', round(r['loss'], 4), 'lr', r['learning_rate'])"
      [ -f "$HERE/results/$label/best.json" ] && "$PY" -c "import json; r=json.load(open('$HERE/results/$label/best.json')); print('$label', 'best', r['update'], round(r['core_tbler'], 4), 'checks', {k: round(v, 4) for k, v in r['development'].items()})"
      finished "$c" && echo "$label finished"
    done ;;
esac
