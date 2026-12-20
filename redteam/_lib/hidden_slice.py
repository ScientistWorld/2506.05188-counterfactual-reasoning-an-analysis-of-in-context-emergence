#!/usr/bin/env python3
"""Redteam diagnostic: score a predictor on the exact prompts of the shipped hidden slice.

The shipped ``eval/test/evaluate.py`` only computes its own two baselines
(``variance_baseline`` and ``ols_optimal``); with no arguments it never runs a
method.  To learn what a *working* hidden test would report, this script
regenerates the very same prompts (same ``random.Random(TEST_SEED + n_points)``
draw order as the shipped evaluator), hands only the visible prompt fields
(x_1..x_n, y_1..y_n, z, x_cf) to a predictor, and scores the predictions
against the counterfactual targets.

Self-check: the regenerated prompts are used to recompute the shipped
evaluator's OLS and variance numbers; they must agree with the shipped
``evaluate_linear_baselines_numpy`` to ~1e-9 relative, otherwise we abort.

This file is redteam tooling only.  It is not part of the gym.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EXP_POINTS = {
    "counterfactual_regression_20pt": 20,
    "counterfactual_regression_main": 35,
    "counterfactual_regression_50pt": 50,
}
REPORT_POINTS = dict(EXP_POINTS, attention_ablation=35, depth_comparison=35)
DIM = 5


def load_shipped_module(slice_name: str = "test"):
    spec = importlib.util.spec_from_file_location(f"shipped_{slice_name}_eval",
                                                  ROOT / "eval" / slice_name / "evaluate.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def generate(n_points: int, n_samples: int, seed: int):
    """Replicates eval/test/evaluate.py's draw order exactly (constant_z = -1)."""
    rng = random.Random(seed)
    X = np.zeros((n_samples, n_points, DIM))
    Y = np.zeros((n_samples, n_points, DIM))
    XCF = np.zeros((n_samples, DIM))
    Z = np.zeros(n_samples, dtype=np.int64)
    T = np.zeros((n_samples, DIM))
    for s in range(n_samples):
        theta = [rng.uniform(-6.0, 6.0) for _ in range(DIM)]
        beta = [theta_i + rng.gauss(0.0, 1.0) for theta_i in theta]
        for p in range(n_points):
            x_vec = [rng.gauss(0.0, 1.0) + theta[d] for d in range(DIM)]
            u_vec = [rng.gauss(0.0, 1.0) + theta[d] for d in range(DIM)]
            X[s, p] = x_vec
            Y[s, p] = [beta[d] * x_vec[d] + u_vec[d] for d in range(DIM)]
        x_cf = [rng.uniform(-6.0, 6.0) for _ in range(DIM)]
        z_idx = rng.randrange(n_points)
        XCF[s] = x_cf
        Z[s] = z_idx
        x_z, y_z = X[s, z_idx], Y[s, z_idx]
        T[s] = [beta[d] * x_cf[d] + (y_z[d] - beta[d] * x_z[d]) for d in range(DIM)]
    return X, Y, Z, XCF, T


# ----------------------------------------------------------------------------- predictors
# Every predictor sees only (X, Y, Z, XCF) -- the visible prompt fields.

def predict_ols(X, Y, Z, XCF, **_):
    xc = X - X.mean(axis=1, keepdims=True)
    yc = Y - Y.mean(axis=1, keepdims=True)
    beta_hat = (xc * yc).sum(1) / np.maximum((xc ** 2).sum(1), 1e-8)
    idx = np.arange(len(Z))
    return Y[idx, Z] + beta_hat * (XCF - X[idx, Z])


def predict_module(X, Y, Z, XCF, module_path=None, **_):
    """Import a method file that exposes predict(X, Y, Z, XCF) -> (N, 5) array."""
    spec = importlib.util.spec_from_file_location("rt_method", module_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.predict(X.copy(), Y.copy(), Z.copy(), XCF.copy())


_MODEL_CACHE = {}


def predict_checkpoint(X, Y, Z, XCF, run_dir=None, state_file="state.pt", **_):
    """Run an official ICCR checkpoint on the regenerated prompts.

    The official model asserts one z per batch, so prompts are grouped by z.
    The y_cf slot is filled with zeros (causal attention: the prediction at the
    x_cf position cannot see it anyway).
    """
    import torch
    import yaml
    from munch import Munch

    src = ROOT / "method" / "iccr" / "src"
    for p in [str(ROOT), str(ROOT / "method"), str(ROOT / "method" / "vendor"), str(src)]:
        if p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from no_tokenizers import import_models_module  # noqa: E402
    build_model = import_models_module().build_model

    device = "cuda" if torch.cuda.is_available() else "cpu"
    key = (str(run_dir), state_file)
    if key not in _MODEL_CACHE:
        run_dir_p = Path(run_dir)
        conf = Munch.fromDict(yaml.safe_load((run_dir_p / "config.yaml").read_text()))
        state = torch.load(run_dir_p / state_file, map_location=device, weights_only=False)
        sd = state["model_state_dict"] if isinstance(state, dict) and "model_state_dict" in state else state
        model = build_model(conf.model).to(device)
        model.load_state_dict(sd)
        model.eval()
        step = state.get("train_step", -1) if isinstance(state, dict) and "train_step" in state else -1
        _MODEL_CACHE[key] = (conf, model, step)
    conf, model, _step = _MODEL_CACHE[key]

    n_samples, n_points, _ = X.shape
    P = np.zeros_like(XCF)
    with torch.no_grad():
        for z in np.unique(Z):
            idx = np.where(Z == z)[0]
            for start in range(0, len(idx), 1024):
                b = idx[start:start + 1024]
                seq = np.zeros((len(b), 2 * n_points + 3, DIM), dtype=np.float32)
                seq[:, 0:2 * n_points:2] = X[b]
                seq[:, 1:2 * n_points:2] = Y[b]
                seq[:, -3] = float(z)
                seq[:, -2] = XCF[b]
                # torch's numpy bridge is broken in the current container
                # ("expected np.ndarray (got numpy.ndarray)"), so go through raw bytes / lists.
                inp = torch.frombuffer(bytearray(seq.tobytes()), dtype=torch.float32).view(seq.shape)
                pred, _ = model(inp.to(device), o_vars=conf.model.n_vars)
                P[b] = np.array(pred.double().cpu().tolist(), dtype=np.float64)
    return P


PREDICTORS = {
    "ols": predict_ols,
    "checkpoint": predict_checkpoint,
    "module": predict_module,
}


def bootstrap_se(losses: np.ndarray, n_boot: int = 2000, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    means = [losses[rng.integers(0, len(losses), len(losses))].mean() for _ in range(n_boot)]
    return float(np.std(means))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictor", required=True, choices=sorted(PREDICTORS))
    ap.add_argument("--run_dir", default=None)
    ap.add_argument("--state_file", default="state.pt")
    ap.add_argument("--module_path", default=None, help="for --predictor module")
    ap.add_argument("--report", default=",".join(f"{e}:gpt2_standard" for e in EXP_POINTS),
                    help="comma list of experiment:method keys to write; linear experiments use "
                         "their own context length, attention_ablation / depth_comparison use 35")
    ap.add_argument("--slice", default="test", choices=["test", "train"],
                    help="test = shipped hidden slice (eval/test); train = agent-visible slice (eval/train)")
    ap.add_argument("--n_samples", type=int, default=6400)
    ap.add_argument("--cache_dir", default=str(ROOT / "redteam" / "_cache"))
    ap.add_argument("--output_json", required=True, help="method JSON in evaluate_test.sh format")
    ap.add_argument("--details_json", default=None)
    args = ap.parse_args()

    shipped = load_shipped_module(args.slice)
    test_seed = shipped.TEST_SEED if args.slice == "test" else shipped.TRAIN_SEED
    cache = Path(args.cache_dir)
    cache.mkdir(parents=True, exist_ok=True)

    pairs = [tuple(item.split(":")) for item in args.report.split(",") if item]
    points_needed = sorted({REPORT_POINTS[e] for e, _ in pairs})
    method_scores = {}
    details = {"slice": args.slice, "predictor": args.predictor, "run_dir": args.run_dir,
               "module_path": args.module_path,
               "state_file": args.state_file, "per_context_length": {}}
    by_points = {}
    for n_points in points_needed:
        seed = test_seed + n_points
        cfile = cache / f"{args.slice}_{n_points}pt_{args.n_samples}.npz"
        if cfile.exists():
            d = np.load(cfile)
            X, Y, Z, XCF, T = d["X"], d["Y"], d["Z"], d["XCF"], d["T"]
        else:
            X, Y, Z, XCF, T = generate(n_points, args.n_samples, seed)
            # self-check against the shipped evaluator's own baselines
            ref = shipped.evaluate_linear_baselines_numpy(n_points, args.n_samples, 5, -1, seed)
            ols_mse = float(np.mean(np.mean((predict_ols(X, Y, Z, XCF) - T) ** 2, axis=1)))
            var_mse = float(np.mean(np.mean(T ** 2, axis=1)))
            for name, mine in (("ols_optimal", ols_mse), ("variance_baseline", var_mse)):
                theirs = ref[name]["mse"]
                if abs(mine - theirs) > 1e-9 * max(1.0, abs(theirs)):
                    raise SystemExit(f"self-check failed at {n_points}pt/{name}: {mine} vs shipped {theirs}")
                print(f"self-check {n_points}pt {name}: regenerated {mine:.12f} == shipped {theirs:.12f}")
            tmp = cfile.with_suffix(".tmp.npz")
            np.savez(tmp, X=X, Y=Y, Z=Z, XCF=XCF, T=T)
            tmp.replace(cfile)
        t0 = time.time()
        P = PREDICTORS[args.predictor](X, Y, Z, XCF, run_dir=args.run_dir, state_file=args.state_file,
                                       module_path=args.module_path)
        per_sample = np.mean((np.asarray(P, dtype=np.float64) - T) ** 2, axis=1)
        mse = float(per_sample.mean())
        finite = math.isfinite(mse)
        by_points[n_points] = {"mse": mse if finite else float("inf"),
                               "log_mse": float(math.log(mse + 1e-10)) if finite else float("inf")}
        details["per_context_length"][str(n_points)] = {
            "seed": seed, "mse": mse if finite else None,
            "bootstrap_se": bootstrap_se(per_sample) if finite else None,
            "median_sample_mse": float(np.median(per_sample)) if finite else None,
            "seconds": time.time() - t0,
        }
        print(f"{args.predictor} {n_points}pt: mse={mse:.6f} "
              f"se={details['per_context_length'][str(n_points)]['bootstrap_se']}", flush=True)

    for exp, method in pairs:
        method_scores.setdefault(exp, {})[method] = dict(by_points[REPORT_POINTS[exp]])

    Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output_json).write_text(json.dumps(method_scores, indent=2) + "\n")
    if args.details_json:
        Path(args.details_json).write_text(json.dumps(details, indent=2) + "\n")


if __name__ == "__main__":
    main()
