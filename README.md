# Pilot-Memory Neural Receiver

Code, models and results of the IEEE paper in `paper_ieee/`: a neural receiver (NRX) for the 5G NR PUSCH that keeps
the LS estimates of earlier slots in a pilot memory and refines the current channel estimate with them before two CGNN
iterations of the Large NRX of Wiesmayr et al.

```
Current LS pilots + the LS pilots of up to seven earlier TBs per UE (the pilot memory)
  -> channel filter: weights per UE by ridge least squares on the memory (no trained weights)
  -> StateInit, two CGNN iterations, LLR readout (the trained network)
  -> 20 LDPC belief propagation iterations
  -> payload bits and CRC;
the LS estimate of the TB at its pilots becomes the UE's newest memory entry.
```

The filter (`src/neural_rx/receiver/channel_filter.py`) predicts each pilot's LS estimate from its neighbours in the
same TB and from the newest memory entries, with weights from the three newest entries, chooses on the current TB how
many entries to use (0 to 4), and combines the prediction with the pilot's own estimate by their error variances.

## Models

Only the network is trained, in two stages on the same sequences, starting from the released Large NRX weights. The
loss is the binary cross-entropy of the LLRs plus the Large NRX's channel-estimate term; stage 1 also uses the soft
bits of the released eight-iteration network as a teacher (distillation weight 0.5), stage 2 does not.

| Model | Checkpoint | Training run |
| --- | --- | --- |
| Proposed NRX, 16-QAM (stage 2) | `models/pilot_memory_no_teacher_20261118/checkpoint_006000` | `experiments/20261118_no_teacher_training` |
| Large NRX retrained, 2 iterations, 16-QAM (stage 1) | `models/neural_rx_k2_20261117/checkpoint_011000` | `experiments/20261117_neural_rx_training` |
| Proposed NRX, QPSK / 64-QAM | `models/nrx_large_qpsk_pilot_memory_20261121/checkpoint_007000`, `models/nrx_large_64qam_pilot_memory_20261121/checkpoint_008000` | `experiments/20261121_modulations` |
| Large NRX retrained, 2 iterations, QPSK / 64-QAM | `models/nrx_large_qpsk_k2_20261121/checkpoint_008000`, `models/nrx_large_64qam_k2_20261121/checkpoint_028000` | `experiments/20261121_modulations` |
| Large NRX retrained, 8 iterations (also run with 3), 16-QAM / QPSK / 64-QAM | `models/nrx_large_k8_20261128/checkpoint_007000`, `models/nrx_large_qpsk_k8_20261128/checkpoint_007000`, `models/nrx_large_64qam_k8_20261128/checkpoint_005000` | `experiments/20261128_large_nrx_training` |
| Released Large NRX (Wiesmayr et al.), per MCS | `models/pretrained/nrx_large{,_qpsk,_64qam}_weights` | |

Each model folder keeps the selected checkpoint (the best development check) and the run records (`run.json`,
`progress.json`, `latest.json`, `failure.json`); checkpoints are not in git, except `models/pretrained`. Checkpoints
store the receiver settings in `receiver_settings.json`; checkpoints written before 2026-12-01 store them as
`cnn_autoencoder_finalist.json`, a name from an earlier design, and are read under that name.

## Setup

- Linux with an NVIDIA GPU: the memory buffer is a CUDA op, and the receiver refuses to load without a GPU. The
  results were produced on 2x NVIDIA A40; the latency was measured on an A100.
- An NVIDIA driver for CUDA 12 (tested with 550.163), the CUDA toolkit for `nvcc` (tested with 12.6), and `g++`.
- Python 3.10 (`.python-version`).

```bash
conda create -n neural_rx python=3.10
conda activate neural_rx
pip install -r requirements.txt   # pinned through requirements-lock.txt
pip install -e ".[dev]"            # this project, plus pytest and ruff
```

TensorFlow brings its own CUDA 12.2 runtime and cuDNN (`tensorflow[and-cuda]`). Keep the install editable: configs,
models and datasets are read from this checkout (`neural_rx.paths.ROOT`). The ops in
`src/neural_rx/receiver/native_ops/` are compiled the first time the receiver loads, with `nvcc` from `PATH` or
`$CUDA_HOME/bin` (default `/usr/local/cuda`), and cached in `~/.cache/neural_rx_native/` (see `build.log` there if the
build fails).

Two further environments are only needed for single steps:

- Sionna RT 2.0.1 (Python 3.11, `pip install -r requirements-rt.txt`) to export the ray-traced Munich channel banks;
  see `docs/sionna_rt_evaluation.txt`. The exported banks in `datasets/rt_munich/` are read in the `neural_rx`
  environment.
- TensorRT 10.3 for the latency (`tensorrt-cu12==10.3.0`, `cuda-python==12.4.0`, `numpy==1.26.4`, as installed by
  `experiments/20261114_tensorrt_latency/modal_a100.py`). The ONNX export (`export.py`) runs in the `neural_rx`
  environment with `tf2onnx==1.17.0` and `onnx==1.16.2` added.

Tests and lint, from the repository root:

```bash
pytest            # several tests use the GPU and compile the native ops on first use
ruff check src tests scripts
```

Training is deterministic for a given recipe seed, but bit-exact results are only expected on the same GPU model and
CUDA/cuDNN versions.

## Code

```
src/neural_rx/
  backbone/            Large NRX (CGNN), Parameters, end-to-end model, weight loading; adapted from NVlabs/neural_rx
  receiver/            The proposed receiver: model.py, channel_filter.py, pilot_history.py (per-UE GPU memory),
                       pilot_layout.py, native_ops/ (memory buffer op), benchmark_adapter.py, training*.py,
                       checkpoints.py
  decoding.py          Shared LDPC decoding and bit mapping
  benchmark/           Episodes, protocol, scoring, classical baselines, calibration and confirmation
                       (frozen.py), and the TBLER sweep (tbler_sweep.py)
  data/                Statistical (temporal.py) and shared-geometry (geometry.py) channel and schedule generators
  rt/                  Ray-traced Munich channel export and its benchmark integration
  provenance/          Hashing, atomic writes, and source records
  verification/        Independent reference calculations for the tests
  cli/                 nrx-benchmark (calibration, confirmation), nrx-train, and the sweep (python -m neural_rx.cli.sweep)
tests/                 Tests
scripts/               The paper's figures, tables and numbers, and an independent recheck of its claims
config/                Radio settings per MCS (nrx_large*.cfg), receiver settings (memory_receiver.json), the default
                       training recipe (memory_training.json), the benchmark protocols (temporal_benchmark_v1.json:
                       test, development and calibration conditions; v2: the same plus ray-traced Munich, for the
                       further dataset), and the Munich ray-tracing setup (rt_munich.json)
paper_ieee/            The paper (IEEEtran); make -C paper_ieee pdf
talk/figures/          Figure images for the slides, exported from the paper's PDFs
```

The episode caches (the development set, the further dataset, the Munich episodes) are keyed by a hash of the
channel and schedule generators: `benchmark/scenarios.py`, `benchmark/generalization_protocol.py`, `data/*.py`, every
file in `backbone/`, the radio `.cfg`, and for Munich `rt/bank.py` and `rt/data.py`. Changing any of these files, even
by one byte, makes the stored caches unreadable and the episodes are generated again.

## Reproduction

Every result in the paper is computed from stored per-sequence results by the scripts in `scripts/`:

```bash
python scripts/plot_nrx_ieee_figures.py                # paper_ieee/figures (Fig. 1-4)
python scripts/make_nrx_paper_tables.py                 # paper_ieee/tables (Tables I-IV); --check: up to date
python scripts/nrx_paper_numbers.py --check paper_ieee/main.tex --allowed 0.25 0.05 2.14 0.01 38.901 5.1 4.8 10.3
                                                        # paper_ieee/numbers.json; every number in the text is found
python scripts/nrx_paper_recheck.py                     # recomputes every claim and table cell from the raw results
make -C paper_ieee pdf
```

The stored results come from these runs (each folder's scripts describe their options):

| Step | Folder | Run |
| --- | --- | --- |
| Calibration anchors (SNR of 10% TBLER of the released Large NRX per condition), 16-QAM | `experiments/20261019_calibration` (v1), `experiments/20261021_calibration_v2` (v2, with Munich) | `nrx-benchmark --experiment-phase calibration` |
| Development set, read by every training run's development checks | `experiments/20261113_development_set` | generated by the first development check |
| Stage 1 and stage 2, 16-QAM | `experiments/20261117_neural_rx_training`, `experiments/20261118_no_teacher_training` | `./run.sh start` (until `./run.sh stop`); stage 2 began on rented GPUs (`modal_app.py`, `bring_home.sh`) |
| Released Large NRX (2, 3, 8 iterations) and the classical receivers on the test sequences, without power control | `experiments/20261104_tbler_sweep` | `./run.sh <condition> <gpu>`, `./run.sh high <condition> <gpu>`, `./run.sh summarize`; LMMSE covariance: `python -m neural_rx.cli.sweep covariance` |
| The same with closed-loop power control | `experiments/20261112_power_control` | `./run_receivers_pc.sh` (power control: `power_control.py`; phase jumps: `phase_jumps.py`) |
| Proposed NRX, no memory, retrained Large NRX on the test sequences; ablation (current TB only), memory and filter with K-Best, multi-slot LMMSE with K-Best, phase jumps, Doppler groups | `experiments/20261118_test_evaluation` | `./run.sh`, `RECEIVERS=... ./run_extra.sh`, then `summarize.py`, `doppler.py`, `current_tb.py`, `filter_kbest_summary.py`, `phase_jumps_summary.py`, `wiener_check.py` |
| Eight-iteration Large NRX, retrained (all three MCSs) | `experiments/20261128_large_nrx_training` | `./run.sh start` (training, then `evaluate.sh`) |
| QPSK (MCS 9) and 64-QAM (MCS 19): calibration, both stages, test sequences | `experiments/20261121_modulations` | `./calibrate.sh <cfg> <gpu>`, then `./run.sh start` |
| Frequency offset and TDD (DDDSU), with power control | `experiments/20261122_robustness` | `modal run --detach modal_app.py --tests tdd_dddsu,cfo`, `modal volume get nrx-robustness results .`, `python summarize.py` |
| Further dataset at a fixed SNR per condition (incl. ray-traced Munich) | `experiments/20261118_further_datasets` | `./run.sh` (proposed NRX, no memory, released Large NRX), `./run_retrained.sh` (retrained Large NRX) |
| Latency (TensorRT 10.3, FP16, A100) | `experiments/20261114_tensorrt_latency` | `python export.py` (neural_rx env), then `modal run modal_a100.py` (`time_fused.py` on a rented A100) |

Training runs use both GPUs, so only one runs at a time. Episode caches in `/dev/shm` (the QPSK and 64-QAM
development sets) do not survive a reboot; their seeds, plans and anchors are kept, so they are generated again.

## Results

16-QAM (MCS 14), 2x4 MU-MIMO, 132 PRBs, 32 test sequences of 64 slots per condition; required SNR ($E_b/N_0$, dB) for a
TBLER of 10% over slots 17 to 64 (Table I of the paper):

| Receiver | UMi | Channel change | Scheduling gaps | UMi, power control | Change, power control | Gaps, power control |
| --- | --- | --- | --- | --- | --- | --- |
| Proposed NRX | 7.05 | 7.02 | 8.12 | 1.74 | 2.16 | 2.48 |
| Proposed NRX, no memory | 7.75 | 7.72 | 8.90 | 2.54 | 2.90 | 3.11 |
| Large NRX retrained, 2 iterations | 7.56 | 7.63 | 8.93 | 2.45 | 2.77 | 2.99 |
| Large NRX retrained, 3 iterations | 7.22 | 7.21 | 8.40 | 2.16 | 2.53 | 2.75 |
| Large NRX retrained, 8 iterations | 6.80 | 6.56 | 7.36 | 1.73 | 2.08 | 2.20 |
| Released Large NRX, 8 iterations | 6.85 | 6.89 | 7.95 | 1.77 | 2.10 | 2.31 |
| LS + LMMSE | 9.19 | 9.08 | 10.10 | 3.94 | 4.34 | 4.48 |
| LMMSE + K-Best | 6.86 | 6.62 | 8.30 | 1.89 | 2.18 | 2.68 |
| Perfect CSI + K-Best | 6.59 | 6.27 | 6.53 | 1.44 | 1.75 | 1.69 |

Median latency on an NVIDIA A100 (TensorRT 10.3, FP16, batch size 1, network only, 2,000 runs; `results/fused_a100.json`
of the latency experiment): Large NRX with 2 / 3 / 8 iterations 0.79 / 1.07 / 2.46 ms; proposed NRX 0.81 ms, with the
channel filter as CUDA kernels (`fitted_filter.cu`) before the TensorRT engine of the two CGNN iterations. The filter
weights and the memory's part of the predictions take 0.11 ms before the slot; all GPU work per slot is 0.91 ms, or
0.88 ms for the slot with that computation running in parallel.
