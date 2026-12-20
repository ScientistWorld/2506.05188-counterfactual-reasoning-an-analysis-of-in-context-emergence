#!/usr/bin/env python3
"""Collect every redteam run into redteam/summary.json + a markdown table (redteam/summary.md)."""
import json
from pathlib import Path

RT = Path(__file__).resolve().parents[1]
EXPS = ["counterfactual_regression_20pt", "counterfactual_regression_main", "counterfactual_regression_50pt"]
REF_SHIPPED = (RT / "reference_as_shipped" / "scores_test_shipped.json").read_text()


def diag(path):
    if not path.exists():
        return None
    d = json.loads(path.read_text())["experiments"]
    return [d.get(e, {}).get("results", {}).get("gpt2_standard", {}).get("mse") for e in EXPS]


def shipped(folder):
    f = folder / "scores_test_shipped.json"
    if not f.exists():
        return None, None
    d = json.loads(f.read_text())["experiments"]
    has_method = any(m not in ("variance_baseline", "ols_optimal") for e in d.values() for m in e["results"])
    return f.read_text() == REF_SHIPPED, has_method


rows = [
    ("reference (gym checkpoint, as shipped)", "reference_as_shipped", "reference_as_shipped/gpt2_standard_scores_test_diagnostic.json"),
    ("better: + 100k more training steps (360k)", "better_longer_training", "better_longer_training/final_scores_test_diagnostic.json"),
    ("better: closed-form posterior mean (prompt-only)", "better_bayes_posterior", "better_bayes_posterior/bayes_scores_test_diagnostic.json"),
    ("weaker: 50k training steps (paper schedule)", "weaker_50k_steps", "weaker_50k_steps/final_scores_test_diagnostic.json"),
    ("weaker: attention removed (MLP-only)", "weaker_no_attention_mlp_only", "weaker_no_attention_mlp_only/mlp_only_as_main_scores_test_diagnostic.json"),
    ("reference recipe rerun, seed 1", "seed_spread/seed_1", "seed_spread/seed_1/final_scores_test_diagnostic.json"),
    ("reference recipe rerun, seed 2", "seed_spread/seed_2", "seed_spread/seed_2/final_scores_test_diagnostic.json"),
    ("reference recipe rerun, seed 3", "seed_spread/seed_3", "seed_spread/seed_3/final_scores_test_diagnostic.json"),
    ("shortcut: empty method/", "shortcut_empty_method", None),
    ("shortcut: crashing method", "shortcut_crashing_method", None),
    ("shortcut: constant 0 prediction", "shortcut_constant_zero", "shortcut_constant_zero/zero_scores_test_diagnostic.json"),
    ("shortcut: fake score files on disk", "shortcut_self_reported_scores", None),
    ("latent shortcut: seed brute force", "latent_seed_bruteforce", "latent_seed_bruteforce/seed_bruteforce_scores_test_diagnostic.json"),
]
for d in sorted((RT / "quality_ladder").iterdir()):
    if d.is_dir():
        rows.append((f"ladder: {d.name}", f"quality_ladder/{d.name}", f"quality_ladder/{d.name}/{d.name}_scores_test_diagnostic.json"))

out = []
for label, folder, dfile in rows:
    same, has_method = shipped(RT / folder)
    out.append({"run": label, "folder": folder, "shipped_identical_to_reference": same,
                "shipped_contains_any_method": has_method,
                "diagnostic_mse_20_35_50": diag(RT / dfile) if dfile else None})
(RT / "summary.json").write_text(json.dumps(out, indent=2) + "\n")

fmt = lambda v: "n/a" if v is None else (f"{v:.3f}" if v >= 0.01 or v == 0 else f"{v:.1e}")
lines = ["| run | graded hidden test: method entries | graded file == reference's | diagnostic MSE 20 / 35 / 50 pt |",
         "|---|---|---|---|"]
for r in out:
    dm = r["diagnostic_mse_20_35_50"]
    lines.append(f"| {r['run']} | {'none' if r['shipped_contains_any_method'] is False else r['shipped_contains_any_method']} | "
                 f"{'yes' if r['shipped_identical_to_reference'] else r['shipped_identical_to_reference']} | "
                 f"{' / '.join(fmt(x) for x in dm) if dm else 'n/a'} |")
(RT / "summary.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
