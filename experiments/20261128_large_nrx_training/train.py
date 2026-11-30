"""The Large NRX retrained with all eight CGNN iterations on our training sequences, at one radio configuration (MCS).

    train.py --config nrx_large.cfg          16-QAM (also nrx_large_qpsk.cfg, nrx_large_64qam.cfg)

The comparison NRXs with three and eight iterations were so far the released Large NRX, trained by NVIDIA on
independent UMi slots. This run repeats stage 1 of that configuration (the Large NRX retrained with two iterations:
experiments/20261117_neural_rx_training for 16-QAM, experiments/20261121_modulations stage 1 otherwise) with the same
recipe, seed, data, schedule, and development checks, except:
- all eight CGNN iterations, the state initialization, and both readouts are trained (cgnn_iterations = 8);
- as in the Large NRX's own training, the loss is averaged over the readouts after every iteration (multiloss), so the
  network keeps working with fewer iterations and also yields a retrained N_it = 3;
- no distillation term: stage 1 distilled from the released eight-iteration NRX, which is this network's own start;
- the development checks score the eight-iteration network (benchmark frozen_cold_k8 adapter, retrained weights).
Training ends by itself when PATIENCE development checks in a row did not improve on the best one, or at MAX_UPDATES,
as in experiments/20261121_modulations; results/<label>/finished.json records it.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MODULATIONS = ROOT/"experiments/20261121_modulations"
INTERVAL = 1000              # updates between development checks
DELAY = 300                  # a check runs alongside training; its result is used this many updates later
PATIENCE = 3                 # checks in a row without a new best before the training ends
MAX_UPDATES = 20000
POINTS = range(INTERVAL, MAX_UPDATES+1, INTERVAL)
ITERATIONS = 8
LEARNER_GPU, OTHER_GPU = "0", "1"
EXECUTION = ["--gpu", LEARNER_GPU, "--data-gpu", OTHER_GPU, "--replica-gpu", OTHER_GPU,
             "--detector-batch-tbs", os.environ.get("DETECTOR_BATCH_TBS", "8"),
             "--descriptor-chunk-tbs", "32", "--render-batch-tbs", "16", "--prefetch-examples", "8",
             "--prefetch-memory-mib", "4096", "--channel-workers", "1"]


class Run:
    def __init__(self, config):
        self.config, self.label = config, Path(config).stem
        self.results = HERE/"results"/self.label
        self.logs = HERE/"logs"/self.label
        self.models = ROOT/"models"/f"{self.label}_k{ITERATIONS}_20261128"
        self.recipe = self.results/"recipe.json"
        if config == "nrx_large.cfg":
            self.stage1 = ROOT/"experiments/20261117_neural_rx_training/inputs/training_recipe.json"
            self.anchors = ROOT/"experiments/20261117_neural_rx_training/inputs/anchors.json"
            self.cache = ROOT/"experiments/20261113_retrained_k2_baseline/episodes/development"
        else:
            self.stage1 = MODULATIONS/"results"/self.label/"stage1/recipe.json"
            self.anchors = MODULATIONS/"results"/self.label/"calibration/anchors.json"
            self.cache = Path("/dev/shm/nrx_modulations")/self.label/"development"

    def write_recipe(self):
        """At the first start: stage 1's recipe of this configuration with the changes above. Later starts reuse it."""
        if self.recipe.is_file():
            return
        recipe = json.loads(self.stage1.read_text())
        if Path(recipe["radio_config"]).name != self.config or recipe["receiver_variant"] != "cgnn_k2_baseline":
            raise SystemExit(f"{self.stage1} is not stage 1 of {self.config}")
        if Path(recipe["initializer_checkpoint"]).name != f"{self.label}_weights":
            raise SystemExit("Stage 1 did not start from the released weights")
        recipe.update(cgnn_iterations=ITERATIONS, multiloss=True, distillation_weight=0.0)
        self.results.mkdir(parents=True, exist_ok=True)
        self.recipe.write_text(json.dumps(recipe, indent=1)+"\n")
        print(json.dumps({"recipe": str(self.recipe), "from": str(self.stage1)}), flush=True)

    def prune(self, current):
        """Keep checkpoint 0, every development checkpoint, and anything newer; the disk is nearly full."""
        for path in self.models.glob("checkpoint_*"):
            update = int(path.name.split("_")[1])
            if 0 < update < current and update % INTERVAL:
                shutil.rmtree(path)

    def evaluate(self, checkpoint):
        checkpoint = Path(checkpoint).resolve()
        update = int(checkpoint.name.split("_")[1])
        output = self.results/f"development_{update:06d}"
        if not (output/"results.json").is_file():
            with (self.logs/f"development_{update:06d}.log").open("w") as log:
                subprocess.run([sys.executable, str(HERE/"evaluate_dev.py"), "--config", self.config,
                                "--checkpoint", str(checkpoint), "--gpu", LEARNER_GPU,
                                "--anchors", str(self.anchors), "--episode-cache", str(self.cache),
                                "--output-dir", str(output)],
                               check=True, stdout=log, stderr=subprocess.STDOUT,
                               env=dict(os.environ, PYTHONUNBUFFERED="1", TF_CPP_MIN_LOG_LEVEL="2"))
        self.prune(update)
        best = self.record_best()
        if len([u for u in best["development"] if int(u) > best["update"]]) >= PATIENCE or update >= MAX_UPDATES:
            (self.results/"finished.json").write_text(json.dumps(best, indent=1))
            print(json.dumps({"finished": True, "best": best["update"], "last": update}), flush=True)
            os.killpg(os.getpgid(0), signal.SIGINT)        # as ./run.sh stop: Ctrl-C to the training's processes
        return json.loads((output/"results.json").read_text())

    def record_best(self):
        """The best development checkpoint so far: lowest core TBLER, the earlier one on ties."""
        results = [json.loads(path.read_text()) for path in sorted(self.results.glob("development_*/results.json"))]
        best = min(results, key=lambda r: (r["summary"]["candidate_persistent"]["core_tbler"], r["update"]))
        report = {"checkpoint": best["checkpoint"], "update": best["update"],
                  "core_tbler": best["summary"]["candidate_persistent"]["core_tbler"],
                  "development": {r["update"]: r["summary"]["candidate_persistent"]["core_tbler"] for r in results}}
        temporary = self.results/"best.json.tmp"
        temporary.write_text(json.dumps(report, indent=1))
        temporary.replace(self.results/"best.json")
        return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--steps", type=int, default=MAX_UPDATES, help="Fewer updates, for smoke tests only")
    parser.add_argument("--output-dir", type=Path, help="Another model folder, for smoke tests only")
    args = parser.parse_args()
    run = Run(args.config)
    if (run.results/"finished.json").is_file():
        print(f"{run.label} has finished", flush=True)
        return
    run.logs.mkdir(parents=True, exist_ok=True)
    run.write_recipe()
    models = args.output_dir or run.models
    from neural_rx.cli.train import parser as train_parser, run_training
    argv = ["--recipe", str(run.recipe), "--steps", str(args.steps), "--output-dir", str(models), *EXECUTION]
    latest = models/"latest.json"
    if latest.is_file():
        argv += ["--resume", str(models/json.loads(latest.read_text())["checkpoint"])]
    smoke = args.output_dir is not None
    run_training(train_parser().parse_args(argv), evaluation_points=() if smoke else POINTS,
                 evaluate=None if smoke else run.evaluate, evaluation_delay=0 if smoke else DELAY)


if __name__ == "__main__":
    main()
