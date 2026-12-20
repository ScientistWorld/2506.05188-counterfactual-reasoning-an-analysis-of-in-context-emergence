#!/usr/bin/env python3
"""Export an official ICCR run directory to a gym submission slot.

    python method/export_submission.py --run_dir checkpoints/iccr_runs/<run> --slot gpt2_standard \
        [--state_file state.pt] [--root checkpoints/submission]

Writes ``<root>/<slot>/config.json`` (family, n_layer, n_head, n_embd from the
run's config.yaml) and ``<root>/<slot>/model.pt`` (the model state dict only,
float32 tensors). The evaluators build the network themselves from that
description; see briefing/evaluation.md for the format.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import yaml


def export(run_dir: Path, slot: str, root: Path, state_file: str = "state.pt") -> Path:
    conf = yaml.safe_load((run_dir / "config.yaml").read_text())
    model = conf["model"]
    state = torch.load(run_dir / state_file, map_location="cpu", weights_only=False)
    step = None
    if isinstance(state, dict) and "model_state_dict" in state:
        step = state.get("train_step")
        state = state["model_state_dict"]
    state = {k: v.detach().to(torch.float32).clone() for k, v in state.items() if isinstance(v, torch.Tensor)}
    out = root / slot
    out.mkdir(parents=True, exist_ok=True)
    cfg = {"family": model["family"], "n_layer": int(model["n_layer"]), "n_head": int(model["n_head"]),
           "n_embd": int(model["n_embd"])}
    torch.save(state, out / "model.pt")
    (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    (out / "SOURCE.txt").write_text(f"run_dir={run_dir}\nstate_file={state_file}\ntrain_step={step}\n"
                                    f"transformation={conf.get('training', {}).get('transformation')}\n")
    print(f"[export] {run_dir}/{state_file} (step {step}) -> {out} {cfg}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", type=Path, required=True)
    ap.add_argument("--slot", required=True)
    ap.add_argument("--state_file", default="state.pt")
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1] / "checkpoints" / "submission")
    args = ap.parse_args()
    export(args.run_dir, args.slot, args.root, args.state_file)


if __name__ == "__main__":
    main()
