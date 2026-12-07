#!/usr/bin/env bash
# The proposed NRX (with and without its memory) and the released Large NRX with eight iterations on the further
# dataset at a fixed SNR per condition, independent of the test sequences and of the development set: the benchmark's
# confirmation dataset (config/temporal_benchmark_v2.json) with TDL, UMi, UMa, channel change, scheduling gaps, closely
# spaced LOS UEs, near-far UEs, and ray-traced Munich channels.
#   ./run.sh          start in tmux (GPU 0)
#   ./run.sh status
set -euo pipefail
cd "$(dirname "$0")/../.."
X=experiments/20261118_further_datasets
PY=${PY:-$HOME/miniforge3/envs/neural_rx/bin/python}
CK=models/pilot_memory_no_teacher_20261118/checkpoint_006000
if [ "${1:-}" = status ]; then
    [ -f $X/results/v2/results.json ] && echo "done" || echo "running or not started ($(ls $X/episodes/v2 2>/dev/null | grep -c npz || true) sequences generated)"
    tmux ls 2>/dev/null | grep further_ || echo "no session is running"
    exit 0
fi
mkdir -p $X/logs
tmux new-session -d -s further_v2 "$PY -m neural_rx.cli.benchmark --experiment-phase confirmation \
    --experiment-checkpoint $CK --experiment-prbs 132 --gpu 0 --episode-cache $X/episodes/v2 \
    --reference-cache $X/reference_cache \
    --experiment-anchors experiments/20261021_calibration_v2/anchors.json \
    --output-dir $X/results/v2 > $X/logs/v2.log 2>&1"
tmux ls
