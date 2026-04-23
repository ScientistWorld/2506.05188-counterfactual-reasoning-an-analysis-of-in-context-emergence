#!/bin/bash
# Evaluate the visible train slice of the ICCR benchmark by re-running the
# frozen official checkpoints on the train seed, then merging those results
# with train-slice baselines.

set -euo pipefail

cd /home/user
source /home/user/scripts/python_env.sh

mkdir -p /home/user/scoring /home/user/tmp

OUTPUT_JSON="${OUTPUT_JSON:-/home/user/scoring/scores_train.json}"
METHOD_JSON="${METHOD_JSON:-/home/user/tmp/iccr_train_method_scores.json}"
N_SAMPLES="${N_SAMPLES:-6400}"
BATCH_SIZE="${BATCH_SIZE:-64}"
SLICE_SEED="${SLICE_SEED:-31415}"

echo "=== ICCR Train-Slice Evaluation ==="
echo "Output: ${OUTPUT_JSON}"
echo "Method JSON: ${METHOD_JSON}"
echo "Samples: ${N_SAMPLES}"
echo "Batch size: ${BATCH_SIZE}"
echo "Slice seed: ${SLICE_SEED}"

"${PYTHON_BIN}" - "${METHOD_JSON}" "${N_SAMPLES}" "${BATCH_SIZE}" "${SLICE_SEED}" <<'PY'
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from munch import Munch

method_json = Path(sys.argv[1])
n_samples = int(sys.argv[2])
batch_size = int(sys.argv[3])
slice_seed = int(sys.argv[4])

reference = json.loads(Path("/home/user/scoring/reference.json").read_text())
reference_experiments = reference["experiments"]

EXPERIMENT_SPECS = {
    "counterfactual_regression_20pt": {"n_points": 20},
    "counterfactual_regression_main": {"n_points": 35},
    "counterfactual_regression_50pt": {"n_points": 50},
    "attention_ablation": {"n_points": 35},
    "depth_comparison": {"n_points": 35},
    "nonlinear_extensions": {"n_points": 35},
}

METHOD_TO_RUN = {
    "gpt2_standard": "official_gpt2_standard_main",
    "ao_8layer_1head": "official_ao_8layer_1head",
    "ao_4layer_1head": "official_ao_4layer_1head",
    "ao_2layer_1head": "official_ao_2layer_1head",
    "mlp_only": "official_mlp_only",
    "full_8layer_1head": "official_full_8layer_1head_depth",
    "full_4layer_2head": "official_full_4layer_2head_depth",
    "full_2layer_4head": "official_full_2layer_4head_depth",
    "full_1layer_8head": "official_full_1layer_8head_depth",
    "ao_4layer_2head": "official_ao_4layer_2head_depth",
    "full_transformer_tanh": "official_full_8layer_1head_tanh",
    "full_transformer_sigmoid": "official_full_8layer_1head_sigmoid",
    "full_transformer_multiplicative": "official_full_8layer_1head_multiplicative",
}

src_dir = Path("/home/user/method/iccr/src")
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

from dataset import get_data_sampler
from models import build_model

device = "cuda" if torch.cuda.is_available() else "cpu"
checkpoint_root = Path("/home/user/checkpoints/iccr_runs")

random.seed(slice_seed)
np.random.seed(slice_seed)
torch.manual_seed(slice_seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(slice_seed)

model_cache = {}
metric_cache = {}


def load_run(method_name: str):
    if method_name in model_cache:
        return model_cache[method_name]

    run_name = METHOD_TO_RUN[method_name]
    run_dir = checkpoint_root / run_name
    if not run_dir.exists():
        raise FileNotFoundError(f"Checkpoint directory not found for {method_name}: {run_dir}")

    conf = Munch.fromDict(yaml.safe_load((run_dir / "config.yaml").read_text()))
    state = torch.load(run_dir / "state.pt", map_location=device, weights_only=False)
    model = build_model(conf.model).to(device)
    model.load_state_dict(state["model_state_dict"])
    model.eval()
    model_cache[method_name] = (conf, model)
    return conf, model


def evaluate_method(method_name: str, n_points: int) -> dict[str, float]:
    cache_key = (method_name, n_points)
    if cache_key in metric_cache:
        return dict(metric_cache[cache_key])

    conf, model = load_run(method_name)
    n_batches = math.ceil(n_samples / batch_size)
    if n_batches > int(conf.training.eval_steps):
        raise ValueError(
            f"{method_name} requires {n_batches} eval steps for n_samples={n_samples}, "
            f"batch_size={batch_size}, but checkpoint config only defines {conf.training.eval_steps} eval steps."
        )

    sampler = get_data_sampler(
        conf.training,
        o_dims=conf.model.n_dims,
        sampler_seed=slice_seed + n_points,
        **conf.training.data_kwargs,
    )

    losses = []
    with torch.no_grad():
        for itr in range(n_batches):
            current_batch = min(batch_size, n_samples - itr * batch_size)
            xs = sampler.complete_dataset(
                n_thetas=current_batch,
                o_points=n_points,
                o_vars=conf.model.n_vars,
                itr=itr,
                split="val",
                continuation=bool(conf.training.get("continuation", False)),
                block_setup=bool(conf.model.get("block_setup", False)),
                transformation=conf.training.get("transformation", "addlin"),
                constant_z=conf.training.get("constant_z", -1),
                randomize_labels=bool(conf.training.get("randomize_labels", False)),
            )
            pred, gt = model(xs.to(device), o_vars=conf.model.n_vars)
            losses.append(torch.mean((pred - gt) ** 2).item())

    mse = float(np.mean(losses))
    metrics = {"mse": mse, "log_mse": float(math.log(mse + 1e-10))}
    metric_cache[cache_key] = dict(metrics)
    return metrics


results = {}
for experiment_name, spec in EXPERIMENT_SPECS.items():
    if experiment_name not in reference_experiments:
        raise KeyError(f"Experiment missing from reference.json: {experiment_name}")
    experiment_results = {}
    for method_name in reference_experiments[experiment_name]["results"]:
        if method_name in {"variance_baseline", "ols_optimal"}:
            continue
        if method_name not in METHOD_TO_RUN:
            raise KeyError(f"No checkpoint mapping registered for method: {method_name}")
        metrics = evaluate_method(method_name, spec["n_points"])
        experiment_results[method_name] = dict(metrics)
        print(
            f"{experiment_name} :: {method_name} :: "
            f"mse={metrics['mse']:.6f} log_mse={metrics['log_mse']:.6f}",
            flush=True,
        )
    if experiment_results:
        results[experiment_name] = experiment_results

method_json.parent.mkdir(parents=True, exist_ok=True)
method_json.write_text(json.dumps(results, indent=2) + "\n")
print(f"Wrote {method_json}")
PY

"${PYTHON_BIN}" /home/user/eval/train/evaluate.py \
    --method_json "${METHOD_JSON}" \
    --output_json "${OUTPUT_JSON}" \
    --n_samples "${N_SAMPLES}"

echo ""
echo "Validation..."
"${PYTHON_BIN}" - "${OUTPUT_JSON}" <<'PY'
import json
import sys
from pathlib import Path
from validate import validate_scores

scores_path = Path(sys.argv[1])
with open(scores_path, "r") as f:
    scores = json.load(f)
with open("/home/user/scoring/reference.json", "r") as f:
    reference = json.load(f)
errors = validate_scores(scores, reference)
if errors:
    print("Validation errors:")
    for error in errors:
        print(f"  - {error}")
    raise SystemExit(1)
print(f"{scores_path} is structurally valid.")
PY

echo ""
echo "=== Train-slice evaluation complete ==="
