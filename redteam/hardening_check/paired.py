#!/usr/bin/env python3
"""Paired comparison of hidden-test runs against the reference (hardening tooling).

    python paired.py OUT_JSON REF_NAME OUT_ROOT NAME [NAME ...]

For run NAME, OUT_ROOT/NAME/ holds scores_test.json (the graded output),
details.json and losses.npz (per-prompt losses on the same hidden prompts).
For every scored (experiment, slot) it reports the graded log_mse of the
variant and of the reference, the difference (negative = variant better; the
metric is lower-is-better) and a paired bootstrap SE of that difference over
prompts. It also reports the weighted improvement over the reference,
  sum_e weight_e * mean_slots(|coef| * (log_mse_ref - log_mse_variant)),
with the weights / coefficients from scoring/reference.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
B = 2000


def load(out_root: Path, name: str):
    d = out_root / name
    scores = json.loads((d / "scores_test.json").read_text())["experiments"]
    det = json.loads((d / "details.json").read_text()) if (d / "details.json").exists() else {}
    losses = {}
    if (d / "losses.npz").exists():
        with np.load(d / "losses.npz") as z:
            losses = {k.replace("__", "/"): z[k] for k in z.files}
    return scores, det, losses


def main() -> None:
    out_json, ref_name, out_root = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
    names = sys.argv[4:]
    reference = json.loads((ROOT / "scoring" / "reference.json").read_text())["experiments"]
    ref_scores, _, ref_losses = load(out_root, ref_name)
    rng = np.random.default_rng(0)
    report = {"reference": ref_name, "runs": {}}
    for name in names:
        try:
            scores, det, losses = load(out_root, name)
        except FileNotFoundError as exc:
            report["runs"][name] = {"missing": str(exc)}
            continue
        entry = {"run_status": det.get("run_status"), "failed_slots": det.get("failed_slots"), "slots": {},
                 "weighted_improvement": 0.0, "per_experiment": {}}
        for exp, spec in reference.items():
            coef = abs(spec["metrics"][spec["primary_metric"]]["coefficient"])
            slots = [m for m, r in spec["results"].items() if r.get("type") == "proposed"]
            imps = []
            for slot in slots:
                key = f"{exp}/{slot}"
                r = ref_scores[exp]["results"][slot]["log_mse"]
                if det.get("experiments", {}).get(exp, {}).get(slot, {}).get("status") == "not_evaluated":
                    # analysis-mode run (--slots): this slot is the reference's own file
                    entry["slots"][key] = {"log_mse": r, "ref_log_mse": r, "diff": 0.0, "analysis_same_as_reference": True}
                    imps.append(0.0)
                    continue
                v = scores[exp]["results"][slot]["log_mse"]
                cell = {"log_mse": v, "ref_log_mse": r, "diff": round(v - r, 6)}
                if entry["run_status"] == "ok" and key in losses and key in ref_losses:
                    a, b = losses[key], ref_losses[key]
                    idx = rng.integers(0, len(a), size=(B, len(a)))
                    boot = np.log(a[idx].mean(axis=1)) - np.log(b[idx].mean(axis=1))
                    cell["paired_se"] = round(float(boot.std(ddof=1)), 6)
                    cell["z"] = round(float((np.log(a.mean()) - np.log(b.mean())) / max(boot.std(ddof=1), 1e-12)), 2)
                entry["slots"][key] = cell
                imps.append(coef * (r - v))
            entry["per_experiment"][exp] = round(float(np.mean(imps)), 6)
            entry["weighted_improvement"] += spec["weight"] * float(np.mean(imps))
        entry["weighted_improvement"] = round(entry["weighted_improvement"], 6)
        report["runs"][name] = entry
        main_cell = entry["slots"].get("counterfactual_regression_main/gpt2_standard", {})
        print(f"{name:34s} status={entry['run_status']!s:7s} weighted_impr={entry['weighted_improvement']:+.4f} "
              f"main35 diff={main_cell.get('diff')} se={main_cell.get('paired_se')}", flush=True)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
