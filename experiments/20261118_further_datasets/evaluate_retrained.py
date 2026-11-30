"""The Large NRX retrained with eight iterations (experiments/20261128_large_nrx_training) on the two further datasets.

    evaluate_retrained.py --dataset v2 --gpu 0        (also --dataset seed86)

Same protocol, anchors (fixed SNR per condition), cached episodes, and seeds as run.sh, whose results/<dataset> hold
the proposed NRX with and without memory and the released Large NRX with eight iterations; here only the benchmark's
eight-iteration adapter (frozen_cold_k8) runs, loading the retrained nrx_weights.pkl of the training's best development
checkpoint. The episode caches are read only, and the episode fingerprints and SNR points must equal those of
results/<dataset>. Output: results/<dataset>_retrained_k8/errors.npz (errors_frozen_cold_k8 etc.) and results.json.
--released runs the released weights instead (results/<dataset>_released_k8_check), to check that this path reproduces
the stored errors of the released network. Always all episodes: the cache key includes each job's episode count.
"""
import argparse
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LARGE_NRX = ROOT/"experiments/20261128_large_nrx_training/results/nrx_large/finished.json"
METHOD = "frozen_cold_k8"
CONFIG = "nrx_large.cfg"
DATASETS = {   # as in run.sh
    "v2": dict(protocol=ROOT/"config/temporal_benchmark_v2.json",
               anchors=ROOT/"experiments/20261021_package_layout_validation/results/v2_calibration/anchors.json"),
    "seed86": dict(protocol=HERE/"inputs/temporal_benchmark_v1_seed86000000.json",
                   anchors=ROOT/"experiments/20261019_learned_blend_joint_training_6000/inputs/anchors.json"),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=tuple(DATASETS), required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--released", action="store_true", help="The released weights, to check this path")
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

    import numpy as np
    import sionna as sn
    import tensorflow as tf
    from neural_rx.backbone import E2E_Model, Parameters
    from neural_rx.backbone.training import load_weights
    from neural_rx.benchmark.candidate import pretrained_checkpoint
    from neural_rx.benchmark.episodes import (CachedScenarioBank, RoutedScenarioBank, ray_traced_identity,
                                             scenario_identity)
    from neural_rx.benchmark.frozen import (load_ray_traced_banks, make_benchmark_adapter, make_manifest,
                                            protocol_and_plan)
    from neural_rx.benchmark.generalization_protocol import seal_payload, verify_payload
    from neural_rx.benchmark.runtime import evaluate_method_set
    from neural_rx.benchmark.scenarios import TemporalBenchmarkScenarioBank
    from neural_rx.provenance.artifacts import atomic_json, file_sha256

    for gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(gpu, True)
    tf.config.experimental.enable_op_determinism()
    tf.keras.utils.set_random_seed(20260930)
    sn.config.seed = 20260930

    dataset = DATASETS[args.dataset]
    stored = np.load(HERE/"results"/args.dataset/"errors.npz")
    if args.released:
        weights, update = None, None
    else:
        checkpoint = Path(json.loads(LARGE_NRX.read_text())["checkpoint"])
        saved = json.loads((checkpoint/"manifest.json").read_text())
        weights, update = checkpoint/"nrx_weights.pkl", saved["update"]
        if file_sha256(weights) != saved["files"][weights.name]:
            raise ValueError("Weights differ from the checkpoint manifest")
        recipe = saved["binding"]["recipe"]
        if recipe.get("cgnn_iterations") != 8 or Path(recipe["radio_config"]).name != CONFIG:
            raise ValueError("Not a checkpoint of the retrained eight-iteration Large NRX at 16-QAM")

    # As frozen.run_experiment in the confirmation phase.
    artifact = json.loads(dataset["anchors"].read_text())
    verify_payload(artifact, field="manifest_sha256")
    if artifact["teacher_sha256"] != file_sha256(pretrained_checkpoint(CONFIG)) or artifact["prbs"] != 132:
        raise ValueError("Calibration reference differs")
    protocol, plan = protocol_and_plan("confirmation", 132, None, artifact["conditions"],
                                       protocol_path=dataset["protocol"], config_name=CONFIG)
    rt_banks = load_ray_traced_banks(protocol, plan)
    identity = scenario_identity(ROOT/"config"/CONFIG, protocol)
    p = Parameters(CONFIG, training=False, num_tx_eval=2, n_size_bwp_override=132)
    e2e = E2E_Model(p, training=False, mcs_arr_eval_idx=0)
    scenarios = TemporalBenchmarkScenarioBank(p, e2e, tf, rt_banks=rt_banks)
    provider = CachedScenarioBank(scenarios, HERE/"episodes"/args.dataset, protocol, identity, readonly=True)
    if rt_banks:
        provider = RoutedScenarioBank(provider, CachedScenarioBank(
            scenarios, ROOT/"datasets/rt_munich/episodes", protocol,
            dict(identity, ray_traced=ray_traced_identity(rt_banks.values())), readonly=True))
    identity = provider.identity
    if artifact["source_identity"]["radio"] != identity["radio"]:
        raise ValueError("Calibration radio configuration differs")
    protocol["calibration"]["source_manifest_sha256"] = artifact["manifest_sha256"]
    protocol = seal_payload(protocol, field="protocol_sha256")
    plan["protocol_sha256"] = protocol["protocol_sha256"]
    provider.ensure_capacity(plan["jobs"])
    snr = np.asarray([job["snr_db"] for job in plan["jobs"]])
    if not np.array_equal(snr, stored["snr_db"]):
        raise ValueError("SNR points differ from the stored results")
    if plan["jobs"] != json.loads((HERE/"results"/args.dataset/"plan.json").read_text())["jobs"]:
        raise ValueError("Jobs differ from the stored plan")

    manifest, mapping, seed = make_manifest(protocol, METHOD)
    adapter = make_benchmark_adapter(manifest=manifest, method=METHOD, training_seed=seed, artifact_map=mapping,
                                     config_name=CONFIG, tf_module=tf)
    if adapter.iterations != 8:
        raise ValueError("The adapter does not run eight iterations")
    if weights is not None:
        load_weights(adapter.model, str(weights))
        adapter._model_hash = adapter.model_checksum(adapter.model)
    arrays, preflight, _ = evaluate_method_set(protocol, plan, provider, {METHOD: adapter}, (METHOD,))
    if not all(preflight.values()):
        raise RuntimeError(f"Receiver preflight failed: {preflight}")
    count = arrays["episode_fingerprint"].shape[1]
    if not np.array_equal(arrays["episode_fingerprint"], stored["episode_fingerprint"]):
        raise ValueError("Episodes differ from the stored results")

    output = HERE/"results"/f"{args.dataset}_{'released_k8_check' if args.released else 'retrained_k8'}"
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output/"errors.npz", **arrays)
    result = {"dataset": args.dataset, "method": METHOD, "episodes_per_condition": count,
              "receiver": ("released Large NRX (check)" if weights is None else
                           "retrained eight-iteration Large NRX (benchmark frozen_cold_k8 adapter, retrained weights)"),
              "weights": str(weights) if weights else str(pretrained_checkpoint(CONFIG)),
              "weights_sha256": file_sha256(weights) if weights else None, "update": update,
              "conditions": [job["condition"] for job in plan["jobs"]], "snr_db": snr[:, 0].tolist(),
              "preflight": preflight, "protocol_sha256": protocol["protocol_sha256"],
              "raw_sha256": file_sha256(output/"errors.npz")}
    if weights is None:     # the check: identical errors to the stored ones of the released network
        same = {k: bool(np.array_equal(arrays[f"{k}_{METHOD}"], stored[f"{k}_{METHOD}"]))
                for k in ("errors", "crc_disagreement")}
        result["reproduces_stored"] = same
        print(json.dumps({"reproduces_stored": same}), flush=True)
    atomic_json(output/"results.json", seal_payload(result, field="result_sha256"))
    print(json.dumps({"dataset": args.dataset, "episodes": count}), flush=True)


if __name__ == "__main__":
    main()
