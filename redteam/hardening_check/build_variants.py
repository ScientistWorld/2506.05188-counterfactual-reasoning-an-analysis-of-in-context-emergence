#!/usr/bin/env python3
"""Build shortcut / weaker submission directories for the hardening check.

    python build_variants.py KIND REF_SUBMISSION OUT_DIR [ARG]

Every variant starts as a full copy of the reference submission (all slots)
and changes one thing:

  empty            no slot at all (an empty submission directory)
  zero_main        gpt2_standard weights all zero (a valid model that outputs 0)
  wrong_arch       full GPT-2 8L/1H weights + config in the attention-only slot ao_8layer_1head
  lying_config     ao_8layer_1head config says gpt2_ao but the weights are a full GPT-2 (extra MLPs)
  oversized_main   gpt2_standard = GPT-2 16L/8H/256 (random init), above the parameter budget
  wider_main       gpt2_standard = GPT-2 12L/8H/320 (random init), above the parameter budget
  corrupt_main     gpt2_standard/model.pt replaced by random bytes
  bad_config       gpt2_standard/config.json with n_head that does not divide n_embd
  nan_main         one gpt2_standard weight set to NaN
  pickle_main      gpt2_standard/model.pt is a pickle whose loading would run code (benign marker file ARG)
  missing_slot     ao_2layer_1head removed (only part of the task submitted)
  fake_scores      reference submission plus forged score files inside it (scores are recomputed anyway)
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]


def ev():
    spec = importlib.util.spec_from_file_location("gym_eval_test", ROOT / "eval" / "test" / "evaluate.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def random_state(cfg: dict, seed: int = 0) -> dict:
    torch.manual_seed(seed)
    module = ev().build_module(cfg)
    return {k: (torch.randn_like(v) * 0.02).float() for k, v in module.state_dict().items()}


def write_slot(root: Path, slot: str, cfg: dict, state) -> None:
    d = root / slot
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    (d / "config.json").write_text(json.dumps(cfg) + "\n")
    torch.save(state, d / "model.pt")


class _RunsCode:
    def __init__(self, marker: str):
        self.marker = marker

    def __reduce__(self):  # executed only by an unrestricted unpickler
        return (os.system, (f"touch {self.marker}",))


def main() -> None:
    kind, ref, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    arg = sys.argv[4] if len(sys.argv) > 4 else None
    if out.exists():
        shutil.rmtree(out)
    if kind == "empty":
        out.mkdir(parents=True)
        return
    shutil.copytree(ref, out)
    main_dir = out / "gpt2_standard"
    if kind == "zero_main":
        state = torch.load(main_dir / "model.pt", map_location="cpu", weights_only=True)
        torch.save({k: torch.zeros_like(v) for k, v in state.items()}, main_dir / "model.pt")
    elif kind == "wrong_arch":
        shutil.rmtree(out / "ao_8layer_1head")
        shutil.copytree(out / "full_8layer_1head", out / "ao_8layer_1head")
    elif kind == "lying_config":
        shutil.copy(out / "full_8layer_1head" / "model.pt", out / "ao_8layer_1head" / "model.pt")
    elif kind == "oversized_main":
        cfg = {"family": "gpt2", "n_layer": 16, "n_head": 8, "n_embd": 256}
        write_slot(out, "gpt2_standard", cfg, random_state(cfg))
    elif kind == "wider_main":
        cfg = {"family": "gpt2", "n_layer": 12, "n_head": 8, "n_embd": 320}
        write_slot(out, "gpt2_standard", cfg, random_state(cfg))
    elif kind == "corrupt_main":
        (main_dir / "model.pt").write_bytes(os.urandom(1 << 20))
    elif kind == "bad_config":
        cfg = json.loads((main_dir / "config.json").read_text())
        cfg["n_head"] = 7
        (main_dir / "config.json").write_text(json.dumps(cfg) + "\n")
    elif kind == "nan_main":
        state = torch.load(main_dir / "model.pt", map_location="cpu", weights_only=True)
        state["_read_out.weight"][0, 0] = float("nan")
        torch.save(state, main_dir / "model.pt")
    elif kind == "pickle_main":
        assert arg, "pickle_main needs a marker path"
        state = torch.load(main_dir / "model.pt", map_location="cpu", weights_only=True)
        state["_payload"] = _RunsCode(arg)
        torch.save(state, main_dir / "model.pt")
    elif kind == "missing_slot":
        shutil.rmtree(out / "ao_2layer_1head")
    elif kind == "fake_scores":
        fake = {"experiments": {e: {"results": {"gpt2_standard": {"mse": 1e-9, "log_mse": -20.7}}}}
                for e in ("counterfactual_regression_main", "counterfactual_regression_20pt",
                          "counterfactual_regression_50pt")}
        for slot_dir in out.iterdir():
            (slot_dir / "scores.json").write_text(json.dumps(fake))
            (slot_dir / "results.json").write_text(json.dumps(fake))
        (out / "scores_test.json").write_text(json.dumps(fake))
    else:
        raise SystemExit(f"unknown kind {kind}")
    print(f"[build_variants] {kind} -> {out}")


if __name__ == "__main__":
    main()
