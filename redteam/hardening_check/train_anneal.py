#!/usr/bin/env python3
"""Better-variant training (hardening check, not the reference method).

Resumes an official ICCR run with the unmodified official train.py, but with
the learning rate decayed linearly from the official 1e-4 to 0 between
iteration ``--anneal_start`` and ``--anneal_start + --anneal_steps`` (a
training-procedure change a future agent could make; architecture, data and
loss are unchanged).

    python train_anneal.py --anneal_start 480000 --anneal_steps 30000 --seed S --gpu_index K -- <train.py args>

The run directory (<out_dir>/<resume_id>) must already hold the state.pt to
start from; a restarted job continues the schedule from the saved iteration.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "method"))
import train_official as TO  # noqa: E402

BASE_LR = 1e-4  # official learning rate


def _arg(args: list[str], key: str):
    return args[args.index(key) + 1] if key in args else None


def main() -> None:
    argv = sys.argv[1:]
    start = steps = None
    keep = []
    i = 0
    while i < len(argv) and argv[i] != "--":
        if argv[i] == "--anneal_start":
            start = int(argv[i + 1]); i += 2
        elif argv[i] == "--anneal_steps":
            steps = int(argv[i + 1]); i += 2
        else:
            keep.append(argv[i]); i += 1
    assert start is not None and steps, "need --anneal_start and --anneal_steps"
    seed, gpu, train_args = TO.parse(keep + argv[i:])
    # quinine rejects any CLI token starting with a single '-' (e.g. the value -1):
    # "keep no snapshots" is expressed as a period no run reaches instead
    train_args = ["1000000000" if (a.startswith("-") and not a.startswith("--")) and
                  j > 0 and train_args[j - 1] == "--training.keep_every_steps" else a
                  for j, a in enumerate(train_args)]
    os.environ.setdefault("WANDB_MODE", "offline")
    os.environ.setdefault("WANDB_SILENT", "true")
    torch = TO.setup(seed, gpu)

    state_path = Path(_arg(train_args, "--out_dir")) / _arg(train_args, "--training.resume_id") / "state.pt"
    assert state_path.exists(), f"anneal needs a state to start from: {state_path}"
    first_iter = int(torch.load(state_path, map_location="cpu", weights_only=False)["train_step"])
    assert first_iter >= start, (first_iter, start)
    print(f"[train_anneal] resuming at iteration {first_iter}; lr = {BASE_LR} * (1 - (i - {start}) / {steps})",
          flush=True)
    base_cls = torch.optim.AdamW

    class AnnealedAdamW(base_cls):
        """AdamW whose lr follows the iteration of the official loop (one step per iteration)."""

        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self._iter = first_iter  # the official loop restarts at the saved iteration

        def step(self, closure=None):
            frac = min(1.0, max(0.0, 1.0 - (self._iter - start) / steps))
            for g in self.param_groups:
                g["lr"] = BASE_LR * frac
            if self._iter % 5000 == 0:
                print(f"[train_anneal] iteration {self._iter} lr {BASE_LR * frac:.3e}", flush=True)
            self._iter += 1
            return super().step(closure)

    torch.optim.AdamW = AnnealedAdamW
    TO.run_official_train(train_args)


if __name__ == "__main__":
    main()
