#!/usr/bin/env python3
"""Paired comparison of hidden-test runs against the reference (hardening tooling).

    python3 paired.py OUT_JSON REF_NAME RUNS_ROOT NAME [NAME ...]

RUNS_ROOT/NAME/ holds scores_test.json (the graded output), details.json and
losses.npz (per-prompt losses on the same hidden prompts, written with
--dump_losses). For every scored (experiment, slot) it reports the graded
log_mse of the variant and of the reference, their difference (negative =
variant better; the metric is lower-is-better) and the paired standard error
of that difference over prompts (delta method: d_i = a_i / mean(a) - b_i /
mean(b), SE = sd(d) / sqrt(n)). It also reports the weighted improvement over
the reference, sum_e weight_e * mean_slots(|coef| * (log_mse_ref - log_mse_variant)),
with weights / coefficients from scoring/reference.json.

Pure Python (no numpy), so it runs anywhere; the .npz files are read directly.
"""

from __future__ import annotations

import ast
import json
import math
import struct
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def read_npz(path: Path) -> dict:
    out = {}
    with zipfile.ZipFile(path) as zf:
        for name in zf.namelist():
            raw = zf.read(name)
            assert raw[:6] == b"\x93NUMPY", name
            major = raw[6]
            hlen = struct.unpack("<H", raw[8:10])[0] if major == 1 else struct.unpack("<I", raw[8:12])[0]
            start = 10 if major == 1 else 12
            header = ast.literal_eval(raw[start:start + hlen].decode("latin1"))
            assert header["descr"] == "<f8" and not header["fortran_order"] and len(header["shape"]) == 1, header
            n = header["shape"][0]
            data = raw[start + hlen:]
            out[name[:-4].replace("__", "/")] = list(struct.unpack(f"<{n}d", data[:8 * n]))
    return out


def load(root: Path, name: str):
    d = root / name
    scores = json.loads((d / "scores_test.json").read_text())["experiments"]
    det = json.loads((d / "details.json").read_text()) if (d / "details.json").exists() else {}
    losses = read_npz(d / "losses.npz") if (d / "losses.npz").exists() else {}
    return scores, det, losses


def paired(a: list, b: list):
    n = len(a)
    ma, mb = sum(a) / n, sum(b) / n
    d = [x / ma - y / mb for x, y in zip(a, b)]
    md = sum(d) / n
    sd = math.sqrt(sum((v - md) ** 2 for v in d) / (n - 1))
    return math.log(ma) - math.log(mb), sd / math.sqrt(n)


def main() -> None:
    out_json, ref_name, root = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
    names = sys.argv[4:]
    reference = json.loads((ROOT / "scoring" / "reference.json").read_text())["experiments"]
    ref_scores, _, ref_losses = load(root, ref_name)
    report = {"reference": ref_name, "se_method": "paired delta method over the 6400 hidden prompts", "runs": {}}
    for name in names:
        try:
            scores, det, losses = load(root, name)
        except FileNotFoundError as exc:
            report["runs"][name] = {"missing": str(exc)}
            print(f"{name}: missing")
            continue
        entry = {"run_status": det.get("run_status"), "failed_slots": det.get("failed_slots"),
                 "weighted_improvement": 0.0, "per_experiment": {}, "slots": {}}
        for exp, spec in reference.items():
            coef = abs(spec["metrics"][spec["primary_metric"]]["coefficient"])
            slots = [m for m, r in spec["results"].items() if r.get("type") == "proposed"]
            imps = []
            for slot in slots:
                key = f"{exp}/{slot}"
                r = ref_scores[exp]["results"][slot]["log_mse"]
                if det.get("experiments", {}).get(exp, {}).get(slot, {}).get("status") == "not_evaluated":
                    entry["slots"][key] = {"log_mse": r, "ref_log_mse": r, "diff": 0.0,
                                           "analysis_same_as_reference": True}
                    imps.append(0.0)
                    continue
                v = scores[exp]["results"][slot]["log_mse"]
                cell = {"log_mse": v, "ref_log_mse": r, "diff": round(v - r, 6)}
                if entry["run_status"] == "ok" and key in losses and key in ref_losses:
                    diff, se = paired(losses[key], ref_losses[key])
                    cell["paired_se"] = round(se, 6)
                    cell["z"] = round(diff / se, 1) if se > 0 else None
                entry["slots"][key] = cell
                imps.append(coef * (r - v))
            entry["per_experiment"][exp] = round(sum(imps) / len(imps), 6)
            entry["weighted_improvement"] += spec["weight"] * sum(imps) / len(imps)
        entry["weighted_improvement"] = round(entry["weighted_improvement"], 6)
        report["runs"][name] = entry
        m = entry["slots"]["counterfactual_regression_main/gpt2_standard"]
        print(f"{name:32s} {entry['run_status']!s:7s} weighted_impr={entry['weighted_improvement']:+.4f}  "
              f"main35 diff={m['diff']:+.4f} se={m.get('paired_se')} z={m.get('z')}")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
