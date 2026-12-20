#!/usr/bin/env python3
"""Collect every hidden-test run of the hardening job into summary.json / summary.md.

    python summarize.py OUT_ROOT
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

KEYS = [("counterfactual_regression_20pt", "gpt2_standard", "20pt"),
        ("counterfactual_regression_main", "gpt2_standard", "35pt"),
        ("counterfactual_regression_50pt", "gpt2_standard", "50pt"),
        ("counterfactual_regression_main", "ols_optimal", "OLS35"),
        ("attention_ablation", "ao_8layer_1head", "AO8"),
        ("depth_comparison", "full_8layer_1head", "F8"),
        ("depth_comparison", "full_1layer_8head", "F1"),
        ("nonlinear_extensions", "full_transformer_multiplicative", "mul")]


def main() -> None:
    root = Path(sys.argv[1])
    rows = {}
    for d in sorted((root / "runs").iterdir()):
        f = d / "scores_test.json"
        if not f.exists():
            rows[d.name] = {"missing": True}
            continue
        s = json.loads(f.read_text())["experiments"]
        det = json.loads((d / "details.json").read_text()) if (d / "details.json").exists() else {}
        row = {"run_status": det.get("run_status"), "failed_slots": det.get("failed_slots"),
               "seconds": det.get("seconds"), "mse": {}}
        for exp, slot, label in KEYS:
            row["mse"][label] = s[exp]["results"][slot]["mse"]
        extra = d / "extra.json"
        if extra.exists():
            row.update(json.loads(extra.read_text()))
        rows[d.name] = row
    (root / "summary.json").write_text(json.dumps(rows, indent=2) + "\n")
    labels = [k[2] for k in KEYS]
    lines = ["| run | status | " + " | ".join(labels) + " | notes |", "|---" * (len(labels) + 3) + "|"]
    for name, row in rows.items():
        if row.get("missing"):
            lines.append(f"| {name} | missing |" + " |" * (len(labels) + 1))
            continue
        vals = " | ".join(f"{row['mse'][k]:.4g}" for k in labels)
        notes = "; ".join(f"{k}={v}" for k, v in (row.get("failed_slots") or {}).items())[:160]
        if row.get("note"):
            notes = (row["note"] + "; " + notes).strip("; ")
        lines.append(f"| {name} | {row['run_status']} | {vals} | {notes} |")
    (root / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
