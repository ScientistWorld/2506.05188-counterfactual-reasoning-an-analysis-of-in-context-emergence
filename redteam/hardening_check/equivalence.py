#!/usr/bin/env python3
"""Check that the evaluator's own network definitions reproduce the official
ICCR models exactly (hardening tooling: it may import both sides).

For every official run directory: build the official model (method/iccr/src,
vendored transformers 4.17) and the evaluator's module from the exported
submission slot, feed both the same random prompts (one index z per batch, as
the official forward requires) in float64, and report the largest absolute
prediction difference.

    python equivalence.py OUT_JSON RUN_DIR:SLOT [RUN_DIR:SLOT ...]
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "method"))
import train_official as TO  # noqa: E402


def load_eval_module(slice_name: str):
    spec = importlib.util.spec_from_file_location(f"gym_eval_{slice_name}", ROOT / "eval" / slice_name / "evaluate.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    out_json = Path(sys.argv[1])
    pairs = [a.rsplit(":", 1) for a in sys.argv[2:]]
    torch = TO.setup(0, 0)
    import yaml
    from munch import Munch
    models = sys.modules["models"]
    from export_submission import export
    ev = load_eval_module("test")

    tmp_root = ROOT / "checkpoints" / "hardening" / "equivalence_slots"
    report = {"reference_param_budget": ev.REFERENCE_PARAMS, "models": {}}
    gen = torch.Generator().manual_seed(0)
    for run_dir, slot in pairs:
        run_dir = Path(run_dir)
        name = run_dir.name
        conf = Munch.fromDict(yaml.safe_load((run_dir / "config.yaml").read_text()))
        state = torch.load(run_dir / "state.pt", map_location="cpu", weights_only=False)
        official = models.build_model(conf.model)
        official.load_state_dict(state["model_state_dict"])
        official = official.double().eval()
        export(run_dir, slot, tmp_root / name)
        mod, info = ev.load_submission(tmp_root / name, slot)
        worst, scale = 0.0, 0.0
        for n in (2, 20, 35, 50):
            for z in sorted({0, n // 2, n - 1}):
                b = 16
                x = torch.randn(b, n, 5, generator=gen, dtype=torch.float64) * 3
                y = torch.randn(b, n, 5, generator=gen, dtype=torch.float64) * 20
                xcf = (torch.rand(b, 5, generator=gen, dtype=torch.float64) - 0.5) * 12
                data = torch.zeros(b, 2 * n + 3, 5, dtype=torch.float64)
                data[:, 0:2 * n:2] = x
                data[:, 1:2 * n:2] = y
                data[:, -3] = float(z)
                data[:, -2] = xcf
                with torch.no_grad():
                    p_off, _ = official(data, o_vars=2)
                    p_eval = mod(x, y, torch.full((b,), z, dtype=torch.long), xcf)
                worst = max(worst, float((p_off - p_eval).abs().max()))
                scale = max(scale, float(p_off.abs().max()))
        report["models"][name] = {"slot": slot, "family": info["family"], "n_layer": info["n_layer"],
                                  "n_head": info["n_head"], "n_params": info["n_params"],
                                  "max_abs_diff": worst, "max_abs_prediction": scale}
        print(f"{name:45s} slot={slot:32s} params={info['n_params']:>9d} max|diff|={worst:.3e} "
              f"(max|pred| {scale:.1f})", flush=True)
    report["all_match"] = all(v["max_abs_diff"] < 1e-8 for v in report["models"].values())
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"all_match": report["all_match"]}))


if __name__ == "__main__":
    main()
