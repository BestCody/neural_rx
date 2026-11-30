#!/usr/bin/env bash
# The retrained Large NRX of one configuration on all test sequences, with eight and with three iterations:
#   ./evaluate.sh nrx_large.cfg        (run by run.sh after the training of that configuration)
# 16-QAM: experiments/20261118_test_evaluation/evaluate.py (settings sweep, sweep_high, power_control); other MCSs:
# experiments/20261121_modulations/evaluate.py (sweep, power_control). Three processes per GPU, as in those runs; a
# sequence a process could not finish (e.g. for lack of GPU memory) is decoded in a last pass with one process per GPU.
# Existing results are not decoded again.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
PY=${PY:-$HOME/miniforge3/envs/neural_rx/bin/python}
CONFIG=${1:?config}
RECEIVERS="neural_rx_k8_trained neural_rx_k3_trained"
CONDITIONS="natural_umi controlled_topology_change schedule_gap_reentry"
if [ "$CONFIG" = nrx_large.cfg ]; then
  DIR=$ROOT/experiments/20261118_test_evaluation SETTINGS="sweep sweep_high power_control" EXTRA=()
else
  DIR=$ROOT/experiments/20261121_modulations SETTINGS="sweep power_control" EXTRA=(--config "$CONFIG")
fi
chain() {   # gpu first last
  for s in $SETTINGS; do for k in $CONDITIONS; do
    "$PY" -u evaluate.py "${EXTRA[@]}" --setting "$s" --condition "$k" --gpu "$1" --receivers $RECEIVERS \
      --first-episode "$2" --last-episode "$3" || echo "$s $k $2-$3 did not finish"
  done; done
}
cd "$DIR"
pids=()
start=0
for worker in 0a 0b 0c 1a 1b 1c; do      # episodes 0-15 on GPU 0, 16-31 on GPU 1
  case $worker in *a) count=6 ;; *) count=5 ;; esac
  chain "${worker:0:1}" "$start" $((start+count)) &
  pids+=($!)
  start=$((start+count))
done
for pid in "${pids[@]}"; do wait "$pid"; done
echo "$(date -u +%FT%TZ) last pass"
chain 0 0 16 & first=$!
chain 1 16 32
wait "$first"
echo "$(date -u +%FT%TZ) evaluation of $CONFIG done"
