"""Export the NRX networks to ONNX for TensorRT timing, as in Wiesmayr et al. (2025).

Scope (as in their code release): the neural network only, with batch size 1, from the received slot and the LS channel
estimate to the LLRs. LS estimation, LDPC decoding, and host-device copies are outside. Networks:

  large_k2, _k3, _k8  released Large NRX (models/pretrained/nrx_large_weights): StateInit, N_it CGNN iterations,
                       LLR readout
  proposed_cgnn        the network of the proposed NRX: StateInit, two CGNN iterations, and LLR readout, with the
                       refined channel as an input. The channel filter runs before it as CUDA kernels
                       (fitted_filter.cu, time_fused.py); build/filter_tables.npz holds the kernels' tables and the
                       TensorFlow receiver's refined channel for the check, build/reference.npz one UMi slot with a
                       full memory (the memory entries are LS estimates, so the network has no second output).

Each exported function is first checked against the original TensorFlow receiver on that slot.

    export.py [--checkpoint DIR]     # writes build/*.onnx, build/*.npz, results/export.json (needs a GPU)
"""
import argparse
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
SWEEP = HERE.parents[1]/"experiments/20261104_tbler_sweep/results"
BUILD = HERE/"build"
CONDITION, SETTING, EPISODE, TB, SNR_INDEX = "natural_umi", "sweep", 0, 24, 8


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, help="checkpoint of the proposed NRX (default: the benchmark's)")
    args = parser.parse_args()
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import numpy as np
    import tensorflow as tf
    import tf2onnx
    from neural_rx.backbone.core import build_backbone, prepare_cgnn_inputs
    from neural_rx.benchmark import tbler_sweep as sweep
    from neural_rx.benchmark.runtime import validate_episode
    from neural_rx.receiver.pilot_history import PilotHistory

    sweep.configure_runtime()
    tf.config.experimental.enable_tensor_float_32_execution(False)
    if args.checkpoint:
        sweep.CHECKPOINT = args.checkpoint.resolve()
    protocol, plan, parameters, bank, anchors = sweep.sweep_context()
    adapter = sweep.make_receiver("candidate_persistent", protocol)
    model, layout, receiver = adapter.model, adapter.layout, adapter.receiver

    # One UMi slot at a mid SNR, with the memory holding the previous seven TBs of both UEs (ages 1-7, own ports).
    job = sweep.sweep_job(plan, anchors, CONDITION)
    # the SNR grid and fingerprint of this sequence, as stored with the sweep (every receiver decoded the same)
    with np.load(SWEEP/SETTING/CONDITION/"frozen_cold_k8"/f"episode_{EPISODE:05d}.npz") as stored:
        snr = stored["snr_db"]
        fingerprint = stored["fingerprint"]
    job = dict(job, snr_db=[float(v) for v in snr])
    episode = validate_episode(bank.generate(job, EPISODE), protocol, job)
    assert np.array_equal(np.asarray(episode.fingerprint), fingerprint)
    point = episode.receiver_inputs[SNR_INDEX]
    assert episode.active[TB-7:TB+1].all() and all((point[t]["ue_ids"] == point[TB]["ue_ids"]).all()
                                                    for t in range(TB-7, TB))
    y = tf.convert_to_tensor(point[TB]["received_grid"][None], tf.complex64)
    ls = tf.convert_to_tensor(point[TB]["ls_channel"][None], tf.float32)
    noise = tf.constant([point[TB]["noise_variance"]], tf.float32)
    active = tf.ones([1, layout.users])
    # The memory as in operation: the receiver decodes the TBs before this one, each leaving its LS estimate.
    adapter.start_episode()
    for t in range(TB):
        adapter.decode_tb(point[t])
    read = adapter._buffer.read(adapter._committed.head, adapter._committed.count,
                                tf.constant(point[TB]["ue_ids"][None]), tf.ones([1, layout.users], tf.bool),
                                tf.constant(TB))
    assert bool(tf.reduce_all(read.valid)) and np.array_equal(read.age.numpy(), np.arange(1, 8)[None, None].repeat(layout.users, 1))
    history_obs, age, ports = read.observations, read.age, read.ports   # newest first
    valid = tf.ones([1, layout.users, 7])

    inputs = prepare_cgnn_inputs(receiver, y, ls, active)
    y_real, pe = inputs[0], inputs[1].numpy()  # a constant in the exported graphs, not an input
    observation = model.observe(ls, noise)
    history = PilotHistory(history_obs, age, ports, tf.cast(valid, tf.bool))
    reference_channel = model.prepare(inputs, observation, history, layout)[1]
    reference_llr, _ = model.detect(inputs, noise, history, observation)
    base = model.base

    def network(cgnn, iterations, channel, y_value, active_value):
        state = cgnn.initialize_state([y_value, pe, channel, active_value, tf.ones([1, layout.users, 1])])
        for iteration in cgnn._iterations[:iterations]:
            state = iteration([state, pe, active_value])
        return cgnn._readout_llrs[0](state)

    y_spec = tf.TensorSpec(y_real.shape, tf.float32, name="rx_slot")
    h_spec = tf.TensorSpec(ls.shape, tf.float32, name="h_hat_ls")
    a_spec = tf.TensorSpec([1, layout.users], tf.float32, name="active")
    c_spec = tf.TensorSpec(ls.shape, tf.float32, name="channel")
    report = {"slot": {"condition": CONDITION, "setting": SETTING, "episode": EPISODE, "tb": TB,
                       "snr_db": float(snr[SNR_INDEX])},
              "checkpoint": str(sweep.CHECKPOINT)}
    BUILD.mkdir(exist_ok=True)

    # The two CGNN iterations of the proposed NRX with the refined channel as an input; the filter kernels
    # (fitted_filter.cu) run right before this engine.
    @tf.function(input_signature=[y_spec, c_spec, a_spec])
    def proposed_cgnn(y_value, channel_value, active_value):
        return network(base, 2, channel_value, y_value, active_value)

    outputs = {"proposed_cgnn": proposed_cgnn(y_real, reference_channel, active).numpy()}
    report["proposed_cgnn_check"] = {
        "llr_max_abs_diff": float(np.max(np.abs(outputs["proposed_cgnn"]-reference_llr.numpy()))),
        "llr_max_abs": float(tf.reduce_max(tf.abs(reference_llr)))}
    tf2onnx.convert.from_function(proposed_cgnn, input_signature=[y_spec, c_spec, a_spec], opset=17,
                                  output_path=str(BUILD/"proposed_cgnn.onnx"))
    feeds = {"proposed_cgnn": {"rx_slot": y_real.numpy(), "channel": reference_channel.numpy(),
                               "active": active.numpy()},
             "filter": {"h_hat_ls": ls.numpy(), "noise_variance": noise.numpy(), "active": active.numpy(),
                        "memory_observations": history_obs.numpy(), "memory_age": age.numpy(),
                        "memory_ports": ports.numpy(), "memory_valid": valid.numpy()}}
    cells = layout.grid_indices
    take = lambda table: np.take_along_axis(table, cells, 1)
    factors = layout.slope_factors
    symbol_cells = np.stack([np.stack([np.flatnonzero(layout.cell_symbol[u] == k) for k in range(layout.dmrs_symbols)])
                             for u in range(layout.users)])
    np.savez(BUILD/"filter_tables.npz", pack=layout.pack_indices.astype(np.int32),
             noise_factors=layout.noise_factors.astype(np.float32),
             neighbor_index=layout.neighbor_indices.astype(np.int32),
             neighbor_valid=layout.neighbor_valid.astype(np.uint8),
             neighbor_delta=layout.neighbor_delta.astype(np.float32),
             cell_symbol=layout.cell_symbol.astype(np.int32), symbol_cells=symbol_cells.astype(np.int32),
             slope_cells=layout.slope_cells.astype(np.int32), cell_of_position=cells.astype(np.int32),
             # a position's offsets within its cell's first-order model, in units of the differences to the
             # neighbouring cells in time and in frequency
             time_factor=(take(factors[..., 0])+take(factors[..., 2])*layout.phi[..., 1]).astype(np.float32),
             frequency_factor=(take(factors[..., 1])+take(factors[..., 3])*layout.phi[..., 2]).astype(np.float32),
             fit_tbs=np.int32(model.channel_filter.fit_tbs), ridge=np.float32(model.channel_filter.ridge),
             reference_channel=reference_channel.numpy())

    weights = {}
    for iterations in (2, 3, 8):
        _, e2e = build_backbone(sweep.CONFIG, iterations, False, num_tx_eval=layout.users,
                                n_size_bwp_override=sweep.PRBS)
        cgnn = e2e._receiver._neural_rx._cgnn

        def make(cgnn, iterations):
            @tf.function(input_signature=[y_spec, h_spec, a_spec])
            def large(y_value, ls_value, active_value):
                return network(cgnn, iterations, ls_value, y_value, active_value)
            return large

        large = make(cgnn, iterations)

        reference, _ = cgnn([y_real, pe, ls, active, tf.ones([1, layout.users, 1])])
        name = f"large_k{iterations}"
        outputs[name] = large(y_real, ls, active).numpy()
        report[f"large_k{iterations}_check"] = {"llr_max_abs_diff": float(np.max(np.abs(outputs[name]-reference[-1][0].numpy())))}
        tf2onnx.convert.from_function(large, input_signature=[y_spec, h_spec, a_spec], opset=17,
                                      output_path=str(BUILD/f"{name}.onnx"))
        feeds[name] = {"rx_slot": y_real.numpy(), "h_hat_ls": ls.numpy(), "active": active.numpy()}
        weights[f"large_k{iterations}"] = int(sum(np.prod(v.shape) for v in [*cgnn._s_init[0].weights,
                                                           *[w for it in cgnn._iterations[:iterations] for w in it.weights],
                                                           *cgnn._readout_llrs[0].weights]))
    report["weights"] = weights
    arrays = {f"{name}/input/{key}": value for name, feed in feeds.items() for key, value in feed.items()}
    arrays.update({f"{name}/output": value for name, value in outputs.items()})
    np.savez(BUILD/"reference.npz", **arrays)
    (HERE/"results").mkdir(exist_ok=True)
    (HERE/"results/export.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
