#!/usr/bin/env python3
"""Run the official ICCR train.py with an explicit seed (redteam tooling).

Usage: train_seeded.py --seed S --gpu_index K -- <train.py args...>

* torch / numpy / random are seeded with S (the official script never seeds the
  model init, so separate runs already differ; this makes them reproducible).
* the data sampler's seed (official default 12032025) becomes 12032025 + S,
  so each seed also sees its own u / w / do / z draws.
* the process is pinned to visible GPU K (mod device_count) with
  torch.cuda.set_device, so two trainings can share a 2-GPU job without
  touching CUDA_VISIBLE_DEVICES.
* memory: the official effective_support_size() materialises three float64
  arrays of length `diversity` (pdf, weights, entropy temporaries) that are only
  used when diversity < 12800.  For the full-diversity uniform setting the theta
  values are reproduced bit-for-bit and the unused arrays are skipped
  (ess = n_values, the exact Shannon ESS of n equal weights).
"""

from __future__ import annotations

import os
import random
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "method" / "iccr" / "src"


def main():
    argv = sys.argv[1:]
    run_seed, gpu_index = 0, 0
    while argv and argv[0] != "--":
        if argv[0] == "--seed":
            run_seed = int(argv[1]); argv = argv[2:]
        elif argv[0] == "--gpu_index":
            gpu_index = int(argv[1]); argv = argv[2:]
        else:
            raise SystemExit(f"unknown arg {argv[0]}")
    argv = argv[1:]

    for p in [ROOT, ROOT / "method", ROOT / "method" / "vendor", SRC]:
        s = str(p)
        if s in sys.path:
            sys.path.remove(s)
        sys.path.insert(0, s)

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from no_tokenizers import import_models_module
    import_models_module()   # train.py's `from models import build_model` then reuses this module

    import numpy as np
    import torch

    torch.set_num_threads(int(os.environ.get("RT_TORCH_THREADS", "2")))
    if torch.cuda.is_available():
        torch.cuda.set_device(gpu_index % torch.cuda.device_count())
        print(f"[train_seeded] seed={run_seed} device=cuda:{torch.cuda.current_device()} "
              f"of {torch.cuda.device_count()}", flush=True)
    random.seed(run_seed)
    np.random.seed(run_seed)
    torch.manual_seed(run_seed)
    torch.cuda.manual_seed_all(run_seed)

    import dataset as iccr_dataset  # method/iccr/src/dataset.py

    orig_get = iccr_dataset.get_data_sampler
    orig_ess = iccr_dataset.effective_support_size

    def get_data_sampler(args, o_dims, sampler_seed=12032025, **kwargs):
        return orig_get(args, o_dims, sampler_seed=sampler_seed + run_seed, **kwargs)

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

    sys.argv = [str(SRC / "train.py")] + argv
    runpy.run_path(str(SRC / "train.py"), run_name="__main__")


if __name__ == "__main__":
    main()
