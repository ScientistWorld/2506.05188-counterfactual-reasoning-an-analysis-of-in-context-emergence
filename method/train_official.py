#!/usr/bin/env python3
"""Run the official ICCR ``train.py`` (method/iccr/src) reproducibly in this container.

Usage:
    python method/train_official.py --seed S [--gpu_index K] -- <official train.py args>

What it adds around the unmodified official training script:

* Seeding. The official script never seeds the model initialisation, so two
  runs of the same recipe differ. ``torch`` / ``numpy`` / ``random`` are seeded
  with S, and the data sampler's seed (official default 12032025) becomes
  12032025 + S, so a recipe + seed fully determines the run (up to GPU
  non-determinism). S = 0 keeps the official sampler seed.
* GPU pinning. With several trainings in one job, the process is pinned to
  visible GPU K (mod device count) via torch.cuda.set_device; CUDA_VISIBLE_DEVICES
  is never touched.
* Container workarounds (no change to model code or training data):
  - the installed ``tokenizers`` wheel breaks ``import transformers`` (missing
    ``tokenizers.trainers``); the ICCR models never tokenize, so the package is
    marked unavailable before transformers is imported;
  - torch's numpy bridge is broken in this image, and the official
    ``effective_support_size`` round-trips through numpy only to compute an
    entropy that, for the full-diversity uniform setting (diversity >= 12800),
    is exactly the number of values. For that setting the latent values are
    reproduced bit-for-bit with the official torch generator and the unused
    arrays are skipped. Every other setting calls the official function.
"""

from __future__ import annotations

import importlib.util
import os
import random
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "method" / "iccr" / "src"


def _prepend(path: Path) -> None:
    s = str(path)
    if s in sys.path:
        sys.path.remove(s)
    sys.path.insert(0, s)


def _import_models():
    """Import method/iccr/src/models.py with the vendored transformers 4.17."""
    if "transformers" not in sys.modules:
        try:
            spec = importlib.util.find_spec("tokenizers")
        except Exception:  # noqa: BLE001
            spec = None
        if spec is not None:
            sys.modules["tokenizers"] = None  # transformers then skips its fast-tokenizer imports
    import models  # noqa: F401  (method/iccr/src/models.py)
    return sys.modules["models"]


def setup(seed: int, gpu_index: int = 0):
    """Prepare sys.path, imports, seeds and the dataset patch. Returns torch."""
    for p in [ROOT, ROOT / "method", ROOT / "method" / "vendor", SRC]:
        _prepend(p)
    _import_models()

    import numpy as np
    import torch

    if torch.cuda.is_available():
        torch.cuda.set_device(gpu_index % torch.cuda.device_count())
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    import dataset as iccr_dataset  # method/iccr/src/dataset.py

    orig_get = iccr_dataset.get_data_sampler
    orig_ess = iccr_dataset.effective_support_size

    def get_data_sampler(args, o_dims, sampler_seed=12032025, **kwargs):
        return orig_get(args, o_dims, sampler_seed=sampler_seed + seed, **kwargs)

    def effective_support_size(n_values, dist="uniform", seed=None, lwr=-6, upr=6):
        if dist != "uniform" or n_values < 12800:
            return orig_ess(n_values, dist, seed=seed, lwr=lwr, upr=upr)
        generator = torch.Generator()
        generator.manual_seed(seed)
        values = torch.rand(n_values, generator=generator)
        values = torch.mul(values, (lwr - upr))
        values = values.add(upr)
        return torch.tensor(float(n_values)), values, None

    iccr_dataset.get_data_sampler = get_data_sampler
    iccr_dataset.effective_support_size = effective_support_size
    print(f"[train_official] seed={seed} sampler_seed={12032025 + seed} "
          f"device={'cuda:%d' % torch.cuda.current_device() if torch.cuda.is_available() else 'cpu'}",
          flush=True)
    return torch


def run_official_train(argv: list[str]) -> None:
    sys.argv = [str(SRC / "train.py")] + argv
    runpy.run_path(str(SRC / "train.py"), run_name="__main__")


def parse(argv: list[str]):
    seed, gpu_index, rest = 0, 0, list(argv)
    while rest and rest[0] != "--":
        if rest[0] == "--seed":
            seed = int(rest[1]); rest = rest[2:]
        elif rest[0] == "--gpu_index":
            gpu_index = int(rest[1]); rest = rest[2:]
        else:
            raise SystemExit(f"unknown argument {rest[0]} (official train.py arguments go after --)")
    return seed, gpu_index, rest[1:]


def main() -> None:
    seed, gpu_index, train_args = parse(sys.argv[1:])
    os.environ.setdefault("WANDB_MODE", "offline")
    os.environ.setdefault("WANDB_SILENT", "true")
    setup(seed, gpu_index)
    run_official_train(train_args)


if __name__ == "__main__":
    main()
