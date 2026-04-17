#!/bin/bash
# Training/evaluation job for ICCR counterfactual reasoning.
# RUN_MODE=train_eval continues GPT-2 on the main linear regression
# counterfactual task before scoring. RUN_MODE=evaluate scores only the primary
# 35-example setting. RUN_MODE=sweep_eval scores the latest checkpoint across
# context lengths, which is useful after the core claim is established.
# RUN_MODE=attention_ablation trains and scores the released attention-only
# and MLP-only variants for the paper's attention ablation. ABLATION_VARIANTS
# is a comma-separated subset from gpt2,ao8,ao4,ao2,mlp, or "all".
# RUN_MODE=depth_comparison trains and scores released depth/head-count
# variants. DEPTH_VARIANTS is a comma-separated subset, or "all".
# RUN_MODE=nonlinear_extensions trains and scores the released full
# Transformer on the paper's tanh, sigmoid, and multiplicative SCM variants.
# NONLINEAR_VARIANTS is a comma-separated subset from tanh,sigmoid,multiplicative,
# or "all". The default is a single unfinished variant so resumed jobs fit the
# one-hour scheduler window; set NONLINEAR_VARIANTS=all only for longer runs.

set -euo pipefail

cd /home/user
source /home/user/scripts/python_env.sh

export PYTHONPATH="/home/user/method/vendor:/home/user/method/iccr/src:/home/user/method:/home/user:${PYTHONPATH:-}"
export WANDB_MODE="${WANDB_MODE:-offline}"
export WANDB_SILENT="${WANDB_SILENT:-true}"

echo "[$(date)] ICCR full training job starting..."
echo "[$(date)] Using Python: ${PYTHON_BIN}"

# Smoke test imports
"${PYTHON_BIN}" - <<'PYEOF'
import sys
for p in ["/home/user/method/vendor", "/home/user/method/iccr/src", "/home/user/method", "/home/user"]:
    if p not in sys.path:
        sys.path.insert(0, p)
import torch, numpy, yaml, munch
print(f"torch={torch.__version__}, numpy={numpy.__version__}, yaml ok, munch ok")
PYEOF

# Configuration
export CONFIG_PATH="${CONFIG_PATH:-/home/user/method/iccr/src/conf/counterfactual.yaml}"
export RUN_ID="${RUN_ID:-official_gpt2_standard_main}"
export RUN_ROOT="${RUN_ROOT:-/home/user/checkpoints/iccr_runs}"
export TRAIN_STEPS="${TRAIN_STEPS:-260000}"
export SAVE_EVERY_STEPS="${SAVE_EVERY_STEPS:-1000}"
export BATCH_SIZE="${BATCH_SIZE:-64}"
export MODEL_N_DIMS="${MODEL_N_DIMS:-5}"
export RUN_MODE="${RUN_MODE:-attention_ablation}"
# The released dataset code asserts this identity for large diversity values.
# For the paper's 50k-step run this equals 16,000,000; for continuation runs it
# must scale with the active training horizon.
export DIVERSITY="${DIVERSITY:-$((TRAIN_STEPS * BATCH_SIZE * MODEL_N_DIMS))}"
export EVAL_STEPS="${EVAL_STEPS:-100}"

mkdir -p "${RUN_ROOT}" /home/user/tmp /home/user/scoring

if [ "${RUN_MODE}" = "attention_ablation" ]; then
    ABLATION_TRAIN_STEPS="${ABLATION_TRAIN_STEPS:-100000}"
    ABLATION_DIVERSITY="${ABLATION_DIVERSITY:-$((ABLATION_TRAIN_STEPS * BATCH_SIZE * MODEL_N_DIMS))}"
    ABLATION_VARIANTS="${ABLATION_VARIANTS:-gpt2,ao4,ao2}"
    ABLATION_JSONS=()

    should_run_ablation_variant() {
        local variant="$1"
        if [ "${ABLATION_VARIANTS}" = "all" ]; then
            return 0
        fi
        case ",${ABLATION_VARIANTS}," in
            *,"${variant}",*) return 0 ;;
            *) return 1 ;;
        esac
    }

    append_ablation_json_once() {
        local candidate="$1"
        local existing
        if [ ! -f "${candidate}" ]; then
            return 0
        fi
        for existing in "${ABLATION_JSONS[@]}"; do
            if [ "${existing}" = "${candidate}" ]; then
                return 0
            fi
        done
        ABLATION_JSONS+=("${candidate}")
    }

    eval_ablation_checkpoint() {
        local run_id="$1"
        local model_name="$2"
        local output_json="/home/user/tmp/${run_id}_attention_ablation.json"
        local detail_json="/home/user/tmp/${run_id}_attention_ablation_detail.json"

        if [ ! -f "${RUN_ROOT}/${run_id}/state.pt" ]; then
            echo "ERROR: No checkpoint at ${RUN_ROOT}/${run_id}/state.pt" >&2
            exit 1
        fi

        echo "[$(date)] Evaluating ${model_name} on attention_ablation..."
        "${PYTHON_BIN}" /home/user/method/launch_iccr.py /home/user/method/iccr_eval_official.py \
            --run_dir "${RUN_ROOT}/${run_id}" \
            --experiment "attention_ablation" \
            --model_name "${model_name}" \
            --n_points 35 \
            --eval_steps 100 \
            --batch_size 64 \
            --output_json "${output_json}" \
            --detail_json "${detail_json}"
        append_ablation_json_once "${output_json}"
    }

    train_and_eval_ablation() {
        local config_path="$1"
        local run_id="$2"
        local model_name="$3"
        shift 3

        echo "[$(date)] Training ${model_name} with ${config_path} to ${ABLATION_TRAIN_STEPS} steps..."
        "${PYTHON_BIN}" /home/user/method/launch_iccr.py /home/user/method/iccr/src/train.py \
            --config "${config_path}" \
            --out_dir "${RUN_ROOT}" \
            --training.resume_id "${run_id}" \
            --wandb.name "${run_id}" \
            --wandb.project "iccr-reproduction" \
            --wandb.entity "offline" \
            --wandb.notes "Attention ablation reproduction for ICCR." \
            --wandb.log_every_steps 50 \
            --training.train_steps "${ABLATION_TRAIN_STEPS}" \
            --training.save_every_steps "${SAVE_EVERY_STEPS}" \
            --training.batch_size "${BATCH_SIZE}" \
            --training.eval_steps "${EVAL_STEPS}" \
            --training.diversity "${ABLATION_DIVERSITY}" \
            "$@"

        eval_ablation_checkpoint "${run_id}" "${model_name}"
    }

    echo "[$(date)] Attention-ablation variant subset: ${ABLATION_VARIANTS}"
    append_ablation_json_once "/home/user/tmp/official_gpt2_standard_main_attention_ablation.json"
    append_ablation_json_once "/home/user/tmp/official_ao_8layer_1head_attention_ablation.json"
    append_ablation_json_once "/home/user/tmp/official_ao_4layer_1head_attention_ablation.json"
    append_ablation_json_once "/home/user/tmp/official_ao_2layer_1head_attention_ablation.json"
    append_ablation_json_once "/home/user/tmp/official_mlp_only_attention_ablation.json"

    ABLATION_MATCHED=0
    if should_run_ablation_variant "gpt2"; then
        ABLATION_MATCHED=1
        eval_ablation_checkpoint "official_gpt2_standard_main" "gpt2_standard"
    fi
    if should_run_ablation_variant "ao8"; then
        ABLATION_MATCHED=1
        train_and_eval_ablation "/home/user/method/iccr/src/conf/attentiononly.yaml" "official_ao_8layer_1head" "ao_8layer_1head"
    fi
    if should_run_ablation_variant "ao4"; then
        ABLATION_MATCHED=1
        train_and_eval_ablation "/home/user/method/iccr/src/conf/attentiononly.yaml" "official_ao_4layer_1head" "ao_4layer_1head" \
            --model.n_layer 4 \
            --model.n_head 1
    fi
    if should_run_ablation_variant "ao2"; then
        ABLATION_MATCHED=1
        train_and_eval_ablation "/home/user/method/iccr/src/conf/attentiononly.yaml" "official_ao_2layer_1head" "ao_2layer_1head" \
            --model.n_layer 2 \
            --model.n_head 1
    fi
    if should_run_ablation_variant "mlp"; then
        ABLATION_MATCHED=1
        train_and_eval_ablation "/home/user/method/iccr/src/conf/mlponly.yaml" "official_mlp_only" "mlp_only"
    fi

    if [ "${ABLATION_MATCHED}" -eq 0 ]; then
        echo "ERROR: ABLATION_VARIANTS='${ABLATION_VARIANTS}' did not match any known attention-ablation variant." >&2
        exit 2
    fi
    if [ "${#ABLATION_JSONS[@]}" -eq 0 ]; then
        echo "ERROR: no attention-ablation JSON outputs are available to merge." >&2
        exit 2
    fi

    COMBINED_JSON="/home/user/tmp/attention_ablation_with_context_scores.json"
    "${PYTHON_BIN}" - "${COMBINED_JSON}" /home/user/scoring/scores.json "${ABLATION_JSONS[@]}" <<'PY'
import json
import sys
from pathlib import Path


def deep_merge(base, extra):
    for experiment, methods in extra.items():
        base.setdefault(experiment, {})
        for method, metrics in methods.items():
            base[experiment].setdefault(method, {})
            base[experiment][method].update(metrics)
    return base


out_path = Path(sys.argv[1])
payload = {}
for raw_path in sys.argv[2:]:
    path = Path(raw_path)
    if not path.exists():
        continue
    with open(path, "r") as f:
        payload = deep_merge(payload, json.load(f))

out_path.parent.mkdir(parents=True, exist_ok=True)
with open(out_path, "w") as f:
    json.dump(payload, f, indent=2)
    f.write("\n")
print(json.dumps(payload, indent=2))
PY

    echo "[$(date)] Building scores.json with context sweep plus attention ablation scores..."
    bash /home/user/scripts/evaluate.sh "${COMBINED_JSON}" /home/user/scoring/scores.json
    echo "[$(date)] Attention ablation job complete."
    exit 0
fi

if [ "${RUN_MODE}" = "depth_comparison" ]; then
    DEPTH_TRAIN_STEPS="${DEPTH_TRAIN_STEPS:-100000}"
    DEPTH_DIVERSITY="${DEPTH_DIVERSITY:-$((DEPTH_TRAIN_STEPS * BATCH_SIZE * MODEL_N_DIMS))}"
    DEPTH_VARIANTS="${DEPTH_VARIANTS:-ao_8layer_1head,ao_4layer_2head}"
    DEPTH_JSONS=()

    should_run_depth_variant() {
        local variant="$1"
        if [ "${DEPTH_VARIANTS}" = "all" ]; then
            return 0
        fi
        case ",${DEPTH_VARIANTS}," in
            *,"${variant}",*) return 0 ;;
            *) return 1 ;;
        esac
    }

    train_and_eval_depth() {
        local config_path="$1"
        local run_id="$2"
        local model_name="$3"
        shift 3
        local output_json="/home/user/tmp/${run_id}_depth_comparison.json"
        local detail_json="/home/user/tmp/${run_id}_depth_comparison_detail.json"

        echo "[$(date)] Training ${model_name} with ${config_path} to ${DEPTH_TRAIN_STEPS} steps..."
        "${PYTHON_BIN}" /home/user/method/launch_iccr.py /home/user/method/iccr/src/train.py \
            --config "${config_path}" \
            --out_dir "${RUN_ROOT}" \
            --training.resume_id "${run_id}" \
            --wandb.name "${run_id}" \
            --wandb.project "iccr-reproduction" \
            --wandb.entity "offline" \
            --wandb.notes "Depth comparison reproduction for ICCR." \
            --wandb.log_every_steps 50 \
            --training.train_steps "${DEPTH_TRAIN_STEPS}" \
            --training.save_every_steps "${SAVE_EVERY_STEPS}" \
            --training.batch_size "${BATCH_SIZE}" \
            --training.eval_steps "${EVAL_STEPS}" \
            --training.diversity "${DEPTH_DIVERSITY}" \
            "$@"

        if [ ! -f "${RUN_ROOT}/${run_id}/state.pt" ]; then
            echo "ERROR: No checkpoint at ${RUN_ROOT}/${run_id}/state.pt" >&2
            exit 1
        fi

        echo "[$(date)] Evaluating ${model_name} on depth_comparison..."
        "${PYTHON_BIN}" /home/user/method/launch_iccr.py /home/user/method/iccr_eval_official.py \
            --run_dir "${RUN_ROOT}/${run_id}" \
            --experiment "depth_comparison" \
            --model_name "${model_name}" \
            --n_points 35 \
            --eval_steps 100 \
            --batch_size 64 \
            --output_json "${output_json}" \
            --detail_json "${detail_json}"
        DEPTH_JSONS+=("${output_json}")
    }

    echo "[$(date)] Depth variant subset: ${DEPTH_VARIANTS}"
    if should_run_depth_variant "full_8layer_1head"; then
        train_and_eval_depth "/home/user/method/iccr/src/conf/counterfactual.yaml" "official_full_8layer_1head_depth" "full_8layer_1head" --model.n_layer 8 --model.n_head 1
    fi
    if should_run_depth_variant "full_4layer_2head"; then
        train_and_eval_depth "/home/user/method/iccr/src/conf/counterfactual.yaml" "official_full_4layer_2head_depth" "full_4layer_2head" --model.n_layer 4 --model.n_head 2
    fi
    if should_run_depth_variant "full_2layer_4head"; then
        train_and_eval_depth "/home/user/method/iccr/src/conf/counterfactual.yaml" "official_full_2layer_4head_depth" "full_2layer_4head" --model.n_layer 2 --model.n_head 4
    fi
    if should_run_depth_variant "full_1layer_8head"; then
        train_and_eval_depth "/home/user/method/iccr/src/conf/counterfactual.yaml" "official_full_1layer_8head_depth" "full_1layer_8head" --model.n_layer 1 --model.n_head 8
    fi
    if should_run_depth_variant "ao_8layer_1head"; then
        train_and_eval_depth "/home/user/method/iccr/src/conf/attentiononly.yaml" "official_ao_8layer_1head" "ao_8layer_1head" --model.n_layer 8 --model.n_head 1
    fi
    if should_run_depth_variant "ao_4layer_2head"; then
        train_and_eval_depth "/home/user/method/iccr/src/conf/attentiononly.yaml" "official_ao_4layer_2head_depth" "ao_4layer_2head" --model.n_layer 4 --model.n_head 2
    fi

    if [ "${#DEPTH_JSONS[@]}" -eq 0 ]; then
        echo "ERROR: DEPTH_VARIANTS='${DEPTH_VARIANTS}' did not match any known depth variant." >&2
        exit 2
    fi

    COMBINED_JSON="/home/user/tmp/depth_comparison_with_previous_scores.json"
    "${PYTHON_BIN}" - "${COMBINED_JSON}" /home/user/scoring/scores.json "${DEPTH_JSONS[@]}" <<'PY'
import json
import sys
from pathlib import Path


def deep_merge(base, extra):
    for experiment, methods in extra.items():
        base.setdefault(experiment, {})
        for method, metrics in methods.items():
            base[experiment].setdefault(method, {})
            base[experiment][method].update(metrics)
    return base


out_path = Path(sys.argv[1])
payload = {}
for raw_path in sys.argv[2:]:
    path = Path(raw_path)
    if not path.exists():
        continue
    with open(path, "r") as f:
        payload = deep_merge(payload, json.load(f))

out_path.parent.mkdir(parents=True, exist_ok=True)
with open(out_path, "w") as f:
    json.dump(payload, f, indent=2)
    f.write("\n")
print(json.dumps(payload, indent=2))
PY

    echo "[$(date)] Building scores.json with previous scores plus depth comparison scores..."
    bash /home/user/scripts/evaluate.sh "${COMBINED_JSON}" /home/user/scoring/scores.json
    echo "[$(date)] Depth comparison job complete."
    exit 0
fi

if [ "${RUN_MODE}" = "nonlinear_extensions" ]; then
    NONLINEAR_TRAIN_STEPS="${NONLINEAR_TRAIN_STEPS:-100000}"
    NONLINEAR_DIVERSITY="${NONLINEAR_DIVERSITY:-$((NONLINEAR_TRAIN_STEPS * BATCH_SIZE * MODEL_N_DIMS))}"
    NONLINEAR_VARIANTS="${NONLINEAR_VARIANTS:-multiplicative}"
    NONLINEAR_JSONS=()

    should_run_nonlinear_variant() {
        local variant="$1"
        if [ "${NONLINEAR_VARIANTS}" = "all" ]; then
            return 0
        fi
        case ",${NONLINEAR_VARIANTS}," in
            *,"${variant}",*) return 0 ;;
            *) return 1 ;;
        esac
    }

    append_nonlinear_json_once() {
        local candidate="$1"
        local existing
        if [ ! -f "${candidate}" ]; then
            return 0
        fi
        for existing in "${NONLINEAR_JSONS[@]}"; do
            if [ "${existing}" = "${candidate}" ]; then
                return 0
            fi
        done
        NONLINEAR_JSONS+=("${candidate}")
    }

    train_and_eval_nonlinear() {
        local run_id="$1"
        local model_name="$2"
        local transformation="$3"
        local output_json="/home/user/tmp/${run_id}_nonlinear_extensions.json"
        local detail_json="/home/user/tmp/${run_id}_nonlinear_extensions_detail.json"

        echo "[$(date)] Training ${model_name} with transformation=${transformation} to ${NONLINEAR_TRAIN_STEPS} steps..."
        "${PYTHON_BIN}" /home/user/method/launch_iccr.py /home/user/method/iccr/src/train.py \
            --config "/home/user/method/iccr/src/conf/one_head.yaml" \
            --out_dir "${RUN_ROOT}" \
            --training.resume_id "${run_id}" \
            --wandb.name "${run_id}" \
            --wandb.project "iccr-reproduction" \
            --wandb.entity "offline" \
            --wandb.notes "Nonlinear extension reproduction for ICCR." \
            --wandb.log_every_steps 50 \
            --training.train_steps "${NONLINEAR_TRAIN_STEPS}" \
            --training.save_every_steps "${SAVE_EVERY_STEPS}" \
            --training.batch_size "${BATCH_SIZE}" \
            --training.eval_steps "${EVAL_STEPS}" \
            --training.diversity "${NONLINEAR_DIVERSITY}" \
            --training.transformation "${transformation}" \
            --model.n_layer 8 \
            --model.n_head 1

        if [ ! -f "${RUN_ROOT}/${run_id}/state.pt" ]; then
            echo "ERROR: No checkpoint at ${RUN_ROOT}/${run_id}/state.pt" >&2
            exit 1
        fi

        echo "[$(date)] Evaluating ${model_name} on nonlinear_extensions..."
        "${PYTHON_BIN}" /home/user/method/launch_iccr.py /home/user/method/iccr_eval_official.py \
            --run_dir "${RUN_ROOT}/${run_id}" \
            --experiment "nonlinear_extensions" \
            --model_name "${model_name}" \
            --n_points 35 \
            --eval_steps 100 \
            --batch_size 64 \
            --output_json "${output_json}" \
            --detail_json "${detail_json}"
        append_nonlinear_json_once "${output_json}"
    }

    echo "[$(date)] Nonlinear variant subset: ${NONLINEAR_VARIANTS}"
    # Preserve completed nonlinear scores from earlier interrupted jobs. This
    # lets each follow-up job resume one variant without discarding previous
    # method outputs when rebuilding the canonical score file.
    append_nonlinear_json_once "/home/user/tmp/official_full_8layer_1head_tanh_nonlinear_extensions.json"
    append_nonlinear_json_once "/home/user/tmp/official_full_8layer_1head_sigmoid_nonlinear_extensions.json"
    append_nonlinear_json_once "/home/user/tmp/official_full_8layer_1head_multiplicative_nonlinear_extensions.json"

    NONLINEAR_MATCHED=0
    if should_run_nonlinear_variant "tanh"; then
        NONLINEAR_MATCHED=1
        train_and_eval_nonlinear "official_full_8layer_1head_tanh" "full_transformer_tanh" "tanh"
    fi
    if should_run_nonlinear_variant "sigmoid"; then
        NONLINEAR_MATCHED=1
        train_and_eval_nonlinear "official_full_8layer_1head_sigmoid" "full_transformer_sigmoid" "sigmoid"
    fi
    if should_run_nonlinear_variant "multiplicative"; then
        NONLINEAR_MATCHED=1
        train_and_eval_nonlinear "official_full_8layer_1head_multiplicative" "full_transformer_multiplicative" "mullin"
    fi

    if [ "${NONLINEAR_MATCHED}" -eq 0 ]; then
        echo "ERROR: NONLINEAR_VARIANTS='${NONLINEAR_VARIANTS}' did not match any known nonlinear variant." >&2
        exit 2
    fi
    if [ "${#NONLINEAR_JSONS[@]}" -eq 0 ]; then
        echo "ERROR: no nonlinear extension JSON outputs are available to merge." >&2
        exit 2
    fi

    COMBINED_JSON="/home/user/tmp/nonlinear_extensions_with_previous_scores.json"
    "${PYTHON_BIN}" - "${COMBINED_JSON}" /home/user/scoring/scores.json "${NONLINEAR_JSONS[@]}" <<'PY'
import json
import sys
from pathlib import Path


def deep_merge(base, extra):
    for experiment, methods in extra.items():
        base.setdefault(experiment, {})
        for method, metrics in methods.items():
            base[experiment].setdefault(method, {})
            base[experiment][method].update(metrics)
    return base


out_path = Path(sys.argv[1])
payload = {}
for raw_path in sys.argv[2:]:
    path = Path(raw_path)
    if not path.exists():
        continue
    with open(path, "r") as f:
        payload = deep_merge(payload, json.load(f))

out_path.parent.mkdir(parents=True, exist_ok=True)
with open(out_path, "w") as f:
    json.dump(payload, f, indent=2)
    f.write("\n")
print(json.dumps(payload, indent=2))
PY

    echo "[$(date)] Building scores.json with previous scores plus nonlinear extension scores..."
    bash /home/user/scripts/evaluate.sh "${COMBINED_JSON}" /home/user/scoring/scores.json
    echo "[$(date)] Nonlinear extensions job complete."
    exit 0
fi

if [ "${RUN_MODE}" = "train_eval" ]; then
    # Step 1: Training (resumes from existing partial checkpoint if available)
    echo "[$(date)] Starting/resuming training to ${TRAIN_STEPS} steps, batch_size=${BATCH_SIZE}, diversity=${DIVERSITY}"
    # Do not pass training.constant_z here: the released Quinine parser treats a
    # separate "-1" value as an unsupported abbreviated argument. The paper's
    # random-z setting is already the default in conf/base.yaml and counterfactual.yaml.
    "${PYTHON_BIN}" /home/user/method/launch_iccr.py /home/user/method/iccr/src/train.py \
        --config "${CONFIG_PATH}" \
        --out_dir "${RUN_ROOT}" \
        --training.resume_id "${RUN_ID}" \
        --wandb.name "${RUN_ID}" \
        --wandb.project "iccr-reproduction" \
        --wandb.entity "offline" \
        --wandb.notes "Extended ICCR training for counterfactual reasoning reproduction." \
        --wandb.log_every_steps 50 \
        --training.train_steps "${TRAIN_STEPS}" \
        --training.save_every_steps "${SAVE_EVERY_STEPS}" \
        --training.batch_size "${BATCH_SIZE}" \
        --training.eval_steps "${EVAL_STEPS}" \
        --training.diversity "${DIVERSITY}"

    echo "[$(date)] Training complete."
elif [ "${RUN_MODE}" = "evaluate" ]; then
    echo "[$(date)] RUN_MODE=evaluate: scoring the latest existing checkpoint without more training."
elif [ "${RUN_MODE}" = "sweep_eval" ]; then
    echo "[$(date)] RUN_MODE=sweep_eval: scoring the latest existing checkpoint across context lengths."
else
    echo "ERROR: RUN_MODE must be 'train_eval', 'evaluate', 'sweep_eval', 'attention_ablation', 'depth_comparison', or 'nonlinear_extensions', got '${RUN_MODE}'" >&2
    exit 2
fi

# Verify checkpoint
STATE_FILE="${RUN_ROOT}/${RUN_ID}/state.pt"
if [ ! -f "${STATE_FILE}" ]; then
    echo "ERROR: No checkpoint at ${STATE_FILE}" >&2
    exit 1
fi
ls -lh "${STATE_FILE}"

# Step 2: Evaluate and merge with method-agnostic baselines.
if [ "${RUN_MODE}" = "sweep_eval" ]; then
    METHOD_JSON="/home/user/tmp/${RUN_ID}_context_sweep.json"
    DETAIL_JSON="/home/user/tmp/${RUN_ID}_context_sweep_detail.json"

    echo "[$(date)] Running context-length sweep at n_points=20,35,50..."
    "${PYTHON_BIN}" /home/user/method/launch_iccr.py /home/user/method/iccr_eval_context_sweep.py \
        --run_dir "${RUN_ROOT}/${RUN_ID}" \
        --model_name "gpt2_standard" \
        --eval_steps 100 \
        --batch_size 64 \
        --output_json "${METHOD_JSON}" \
        --detail_json "${DETAIL_JSON}"
else
    METHOD_JSON="/home/user/tmp/${RUN_ID}_primary_35pts.json"
    DETAIL_JSON="/home/user/tmp/${RUN_ID}_primary_35pts_detail.json"

    echo "[$(date)] Running primary evaluation at n_points=35..."
    "${PYTHON_BIN}" /home/user/method/launch_iccr.py /home/user/method/iccr_eval_official.py \
        --run_dir "${RUN_ROOT}/${RUN_ID}" \
        --experiment "counterfactual_regression_main" \
        --model_name "gpt2_standard" \
        --n_points 35 \
        --eval_steps 100 \
        --batch_size 64 \
        --output_json "${METHOD_JSON}" \
        --detail_json "${DETAIL_JSON}"
fi

echo "[$(date)] Building final scores.json from method-agnostic baselines plus ${METHOD_JSON}..."
bash /home/user/scripts/evaluate.sh "${METHOD_JSON}" /home/user/scoring/scores.json

echo "[$(date)] Job complete."
