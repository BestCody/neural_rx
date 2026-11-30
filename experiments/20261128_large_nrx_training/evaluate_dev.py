"""Development TBLER of one checkpoint of the retrained eight-iteration Large NRX, scored as in stage 1.

The benchmark's eight-iteration adapter (frozen_cold_k8) loads the checkpoint's nrx_weights.pkl, as stage 1's checks
load the retrained two-iteration weights into frozen_cold_k2; same development protocol, cached episodes, seeds, and
core-condition scoring (experiments/20261121_modulations/evaluate_dev.py, development_bank). The result is stored under
summary["candidate_persistent"], which the trainer reads.
"""
import argparse
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0]/"20261121_modulations"))
METHOD = "frozen_cold_k8"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Radio configuration, e.g. nrx_large.cfg")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--anchors", type=Path, required=True)
    parser.add_argument("--episode-cache", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--episodes", type=int, help="Fewer episodes per condition, for smoke tests only")
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

    import numpy as np
    import sionna as sn
    import tensorflow as tf
    from evaluate_dev import development_bank
    from neural_rx.backbone.training import load_weights
    from neural_rx.benchmark.frozen import make_benchmark_adapter, make_manifest
    from neural_rx.benchmark.generalization_protocol import seal_payload
    from neural_rx.benchmark.runtime import evaluate_method_set
    from neural_rx.benchmark.scoring import method_summary
    from neural_rx.provenance.artifacts import atomic_json, file_sha256

    for gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(gpu, True)
    tf.config.experimental.enable_op_determinism()
    tf.keras.utils.set_random_seed(20260930)
    sn.config.seed = 20260930

    checkpoint = args.checkpoint.resolve()
    saved = json.loads((checkpoint/"manifest.json").read_text())
    weights = checkpoint/"nrx_weights.pkl"
    if file_sha256(weights) != saved["files"][weights.name]:
        raise ValueError("Weights differ from the checkpoint manifest")
    recipe = saved["binding"]["recipe"]
    if recipe.get("receiver_variant") != "cgnn_k2_baseline" or recipe.get("cgnn_iterations") != 8:
        raise ValueError("Not a checkpoint of the retrained eight-iteration Large NRX")
    if Path(recipe["radio_config"]).name != args.config:
        raise ValueError("Checkpoint was trained for another radio configuration")

    protocol, plan, provider, identity = development_bank(args.config, args.anchors, args.episode_cache,
                                                          args.episodes, tf, reference=METHOD)
    manifest, mapping, seed = make_manifest(protocol, METHOD)
    adapter = make_benchmark_adapter(manifest=manifest, method=METHOD, training_seed=seed, artifact_map=mapping,
                                     config_name=args.config, tf_module=tf)
    if adapter.iterations != 8:
        raise ValueError("The adapter does not run eight iterations")
    load_weights(adapter.model, str(weights))
    adapter._model_hash = adapter.model_checksum(adapter.model)
    arrays, preflight, _ = evaluate_method_set(protocol, plan, provider, {METHOD: adapter}, (METHOD,))
    if not all(preflight.values()):
        raise RuntimeError(f"Receiver preflight failed: {preflight}")

    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output/"errors.npz", **arrays)
    summary = method_summary([arrays], METHOD, protocol, "development")
    bank = seal_payload({"protocol": protocol["protocol_sha256"], "episode_identity": identity,
                         "fingerprints": arrays["episode_fingerprint"].tolist()}, field="bank_sha256")["bank_sha256"]
    result = {"phase": "development", "config": args.config, "checkpoint": str(checkpoint), "update": saved["update"],
              "method": "retrained eight-iteration Large NRX (benchmark frozen_cold_k8 adapter, retrained weights)",
              "weights_sha256": file_sha256(weights), "bank_sha256": bank, "preflight": preflight,
              "protocol_sha256": protocol["protocol_sha256"], "episodes_per_condition": plan["episodes_per_condition"],
              "summary": {"candidate_persistent": summary}, "raw_sha256": file_sha256(output/"errors.npz")}
    atomic_json(output/"results.json", seal_payload(result, field="result_sha256"))
    print(json.dumps({"update": saved["update"], "core_tbler": summary["core_tbler"],
                      "core_errors": summary["core_errors"], "core_blocks": summary["core_blocks"]}), flush=True)


if __name__ == "__main__":
    main()
