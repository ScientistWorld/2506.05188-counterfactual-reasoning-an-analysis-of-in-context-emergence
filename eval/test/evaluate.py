#!/usr/bin/env python3
"""Hidden test for the in-context counterfactual prediction benchmark.

What this evaluator does (no method code is imported or executed):

1. Builds the hidden prompt sets in memory from a 128-bit secret that lives only
   in this file (the generator is the paper's Appendix C / Table 1 SCM).
2. For every submission slot it loads ``<submission_root>/<slot>/config.json``
   and ``model.pt`` (``torch.load(weights_only=True)``: tensors only), checks
   the slot's architecture constraint, builds the network with its OWN module
   definitions below, and runs it on the prompt inputs (x_1, y_1, ..., x_n,
   y_n, z, x_cf). Nothing the method wrote other than weights and the
   architecture description is read.
3. Only after all predictions exist are the counterfactual targets built, and
   every number in the output is recomputed here from the raw predictions.

If any slot's files are missing or unreadable, fail the architecture
constraint, or produce non-finite / misshaped predictions, the RUN is failed:
every slot of every experiment gets the worst value (the MSE of the best
prompt-ignoring constant predictor on the same prompts). Every reported MSE is
capped at that value.

Usage (the grader runs scripts/evaluate_test.sh with no arguments):
    python -I eval/test/evaluate.py --submission_root checkpoints/submission \
        --output_json scoring/scores_test.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

# ----------------------------------------------------------------------------- hidden slice
_SECRET = 0xBCE158005BC5C58369E78A4902F813CB
N_PROMPTS = 6400
DIMS = 5
TAU = 1.0 / 13.0
MUL_SCALE = 3410.4 ** -0.5
MAX_POINTS = 50                     # largest context; z indexes 0..n-1
MIN_POSITIONS = 2 * MAX_POINTS + 2  # x1,y1,...,x50,y50,z,x_cf

# prompt set name -> (context length, transformation, stream id)
PROMPT_SETS = {
    "lin20": (20, "addlin", 1),
    "lin35": (35, "addlin", 2),
    "lin50": (50, "addlin", 3),
    "tanh35": (35, "tanh", 4),
    "sigmoid35": (35, "sigmoid", 5),
    "mul35": (35, "mullin", 6),
}

# experiment -> {slot: prompt set}, {baseline: (kind, prompt set)}
EXPERIMENTS = {
    "counterfactual_regression_20pt": {
        "slots": {"gpt2_standard": "lin20"},
        "baselines": {"variance_baseline": ("constant", "lin20"), "ols_optimal": ("ols", "lin20")},
    },
    "counterfactual_regression_main": {
        "slots": {"gpt2_standard": "lin35"},
        "baselines": {"variance_baseline": ("constant", "lin35"), "ols_optimal": ("ols", "lin35")},
    },
    "counterfactual_regression_50pt": {
        "slots": {"gpt2_standard": "lin50"},
        "baselines": {"variance_baseline": ("constant", "lin50"), "ols_optimal": ("ols", "lin50")},
    },
    "attention_ablation": {
        "slots": {"ao_8layer_1head": "lin35", "ao_4layer_1head": "lin35", "ao_2layer_1head": "lin35"},
        "baselines": {"variance_baseline": ("constant", "lin35"), "ols_optimal": ("ols", "lin35")},
    },
    "depth_comparison": {
        "slots": {
            "full_8layer_1head": "lin35",
            "full_4layer_2head": "lin35",
            "full_2layer_4head": "lin35",
            "full_1layer_8head": "lin35",
            "ao_4layer_2head": "lin35",
        },
        "baselines": {"variance_baseline": ("constant", "lin35"), "ols_optimal": ("ols", "lin35")},
    },
    "nonlinear_extensions": {
        "slots": {
            "full_transformer_tanh": "tanh35",
            "full_transformer_sigmoid": "sigmoid35",
            "full_transformer_multiplicative": "mul35",
        },
        "baselines": {
            "variance_tanh": ("constant", "tanh35"),
            "variance_sigmoid": ("constant", "sigmoid35"),
            "variance_multiplicative": ("constant", "mul35"),
        },
    },
}

TRANSFORMER_FAMILIES = ("gpt2", "gpt2_ao", "gpt2_mlp")
RECURRENT_FAMILIES = ("lstm", "gru", "rnn")
ALL_FAMILIES = TRANSFORMER_FAMILIES + RECURRENT_FAMILIES

# Architecture constraint per slot. The main slot may use any listed family
# within the parameter budget of the paper's STANDARD model (12 layers, 8 heads,
# width 256); the ablation / depth / nonlinear slots fix the paper's
# architecture class and allow width <= 256.
REFERENCE_SHAPE = {"family": "gpt2", "n_layer": 12, "n_head": 8, "n_embd": 256}
SLOTS = {
    "gpt2_standard": {"families": ALL_FAMILIES, "max_params": "reference"},
    "ao_8layer_1head": {"families": ("gpt2_ao",), "n_layer": 8, "n_head": 1, "max_embd": 256},
    "ao_4layer_1head": {"families": ("gpt2_ao",), "n_layer": 4, "n_head": 1, "max_embd": 256},
    "ao_2layer_1head": {"families": ("gpt2_ao",), "n_layer": 2, "n_head": 1, "max_embd": 256},
    "full_8layer_1head": {"families": ("gpt2",), "n_layer": 8, "n_head": 1, "max_embd": 256},
    "full_4layer_2head": {"families": ("gpt2",), "n_layer": 4, "n_head": 2, "max_embd": 256},
    "full_2layer_4head": {"families": ("gpt2",), "n_layer": 2, "n_head": 4, "max_embd": 256},
    "full_1layer_8head": {"families": ("gpt2",), "n_layer": 1, "n_head": 8, "max_embd": 256},
    "ao_4layer_2head": {"families": ("gpt2_ao",), "n_layer": 4, "n_head": 2, "max_embd": 256},
    "full_transformer_tanh": {"families": ("gpt2",), "n_layer": 8, "n_head": 1, "max_embd": 256},
    "full_transformer_sigmoid": {"families": ("gpt2",), "n_layer": 8, "n_head": 1, "max_embd": 256},
    "full_transformer_multiplicative": {"families": ("gpt2",), "n_layer": 8, "n_head": 1, "max_embd": 256},
}

# State-dict entries the official ICCR code writes that the forward pass never
# uses (probe heads, attention mask buffers, the unused token embedding, the
# unused second LayerNorm of MLP-only blocks). Anything else unexpected fails.
_IGNORABLE_PREFIXES = ("_read_beta.", "_read_x.", "_read_y.", "_read_xcf.", "_read_xdiff.", "_read_bx.",
                       "_backbone.wte.")
_IGNORABLE_SUFFIXES = (".attn.bias", ".attn.masked_bias")
MAX_FILE_BYTES = 1 << 30


def _generator(stream_id: int) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(entropy=_SECRET, spawn_key=(stream_id,))))


def _transform(kind: str, x, w, u):
    if kind == "addlin":
        return x * w + u
    if kind == "mullin":
        return MUL_SCALE * x * w * u
    if kind == "tanh":
        return np.tanh(TAU * (x * w + u))
    if kind == "sigmoid":
        return 1.0 / (1.0 + np.exp(-TAU * (x * w + u)))
    raise ValueError(kind)


def _draw(set_name: str):
    """Draw one prompt set. Returns visible inputs and the hidden latents."""
    n, kind, stream = PROMPT_SETS[set_name]
    rng = _generator(stream)
    theta = rng.uniform(-6.0, 6.0, size=(N_PROMPTS, DIMS))
    beta = theta + rng.standard_normal((N_PROMPTS, DIMS))
    x = theta[:, None, :] + rng.standard_normal((N_PROMPTS, n, DIMS))
    u = theta[:, None, :] + rng.standard_normal((N_PROMPTS, n, DIMS))
    y = _transform(kind, x, beta[:, None, :], u)
    x_cf = rng.uniform(-6.0, 6.0, size=(N_PROMPTS, DIMS))
    z = rng.integers(0, n, size=N_PROMPTS)
    return {"x": x, "y": y, "z": z, "x_cf": x_cf}, {"beta": beta, "u_z": u[np.arange(N_PROMPTS), z], "kind": kind}


def prompt_inputs(set_name: str) -> dict:
    inputs, _ = _draw(set_name)
    return inputs


def counterfactual_targets(set_name: str) -> np.ndarray:
    """Rebuilt from the secret after the predictions exist."""
    inputs, hidden = _draw(set_name)
    return _transform(hidden["kind"], inputs["x_cf"], hidden["beta"], hidden["u_z"])


# ----------------------------------------------------------------------------- torch <-> numpy
def _to_tensor(arr: np.ndarray, dtype=torch.float64) -> torch.Tensor:
    arr = np.ascontiguousarray(arr)
    try:
        return torch.from_numpy(arr).to(dtype)
    except (TypeError, RuntimeError):  # some containers ship a broken numpy bridge
        np_dtype = np.int64 if dtype == torch.long else np.float64
        t_dtype = torch.long if dtype == torch.long else torch.float64
        buf = bytearray(np.ascontiguousarray(arr, dtype=np_dtype).tobytes())
        return torch.frombuffer(buf, dtype=t_dtype).view(arr.shape).to(dtype)


def _to_numpy(t: torch.Tensor) -> np.ndarray:
    t = t.detach().to("cpu", torch.float64).contiguous()
    try:
        return t.numpy().copy()
    except (TypeError, RuntimeError):
        return np.array(t.tolist(), dtype=np.float64)


# ----------------------------------------------------------------------------- model family
class Conv1D(nn.Module):
    """y = x W + b with W of shape (in, out), as in GPT-2."""

    def __init__(self, n_in: int, n_out: int):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(n_in, n_out))
        self.bias = nn.Parameter(torch.zeros(n_out))

    def forward(self, x):
        return torch.matmul(x, self.weight) + self.bias


class CausalSelfAttention(nn.Module):
    def __init__(self, d: int, n_head: int):
        super().__init__()
        self.n_head = n_head
        self.c_attn = Conv1D(d, 3 * d)
        self.c_proj = Conv1D(d, d)

    def forward(self, h):
        b, l, d = h.shape
        hd = d // self.n_head
        q, k, v = self.c_attn(h).split(d, dim=2)
        q = q.view(b, l, self.n_head, hd).permute(0, 2, 1, 3)
        k = k.view(b, l, self.n_head, hd).permute(0, 2, 1, 3)
        v = v.view(b, l, self.n_head, hd).permute(0, 2, 1, 3)
        w = torch.matmul(q, k.transpose(-1, -2)) / (hd ** 0.5)
        causal = torch.ones(l, l, dtype=torch.bool, device=h.device).tril()
        w = torch.where(causal, w, torch.tensor(-1e4, dtype=w.dtype, device=w.device))
        w = torch.softmax(w, dim=-1)
        out = torch.matmul(w, v).permute(0, 2, 1, 3).reshape(b, l, d)
        return self.c_proj(out)


class MLP(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.c_fc = Conv1D(d, 4 * d)
        self.c_proj = Conv1D(4 * d, d)

    def forward(self, h):
        a = self.c_fc(h)
        a = 0.5 * a * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (a + 0.044715 * torch.pow(a, 3.0))))
        return self.c_proj(a)


class Block(nn.Module):
    def __init__(self, family: str, d: int, n_head: int):
        super().__init__()
        self.family = family
        self.ln_1 = nn.LayerNorm(d, eps=1e-5)
        if family in ("gpt2", "gpt2_ao"):
            self.attn = CausalSelfAttention(d, n_head)
        if family == "gpt2":
            self.ln_2 = nn.LayerNorm(d, eps=1e-5)
        if family in ("gpt2", "gpt2_mlp"):
            self.mlp = MLP(d)

    def forward(self, h):
        if self.family == "gpt2":
            h = h + self.attn(self.ln_1(h))
            return h + self.mlp(self.ln_2(h))
        if self.family == "gpt2_ao":
            return h + self.attn(self.ln_1(h))
        return h + self.mlp(self.ln_1(h))  # gpt2_mlp


class Backbone(nn.Module):
    def __init__(self, family: str, n_layer: int, n_head: int, d: int, n_pos: int):
        super().__init__()
        self.wpe = nn.Embedding(n_pos, d)
        self.h = nn.ModuleList([Block(family, d, n_head) for _ in range(n_layer)])
        if family == "gpt2_mlp":
            self.ln_f = nn.LayerNorm(d, eps=1e-5)
        self.family = family

    def forward(self, e):
        h = e + self.wpe.weight[: e.shape[1]].unsqueeze(0)
        for block in self.h:
            h = block(h)
        if self.family == "gpt2_mlp":
            h = self.ln_f(h)
        return h


class TransformerPredictor(nn.Module):
    """Token layout of the official ICCR model: x/y/x_cf tokens through a linear
    read-in, the index token through an embedding table, learned positions."""

    def __init__(self, family, n_layer, n_head, n_embd, n_pos, n_z):
        super().__init__()
        self._read_in = nn.Linear(DIMS, n_embd)
        self._z_embed = nn.Embedding(n_z, n_embd)
        self._backbone = Backbone(family, n_layer, n_head, n_embd, n_pos)
        self._read_out = nn.Linear(n_embd, DIMS)

    def forward(self, x, y, z, x_cf):
        b, n, d = x.shape
        xy = torch.stack([x, y], dim=2).reshape(b, 2 * n, d)
        e = torch.cat([self._read_in(xy), self._z_embed(z).unsqueeze(1), self._read_in(x_cf).unsqueeze(1)], dim=1)
        return self._read_out(self._backbone(e)[:, -1])


class RecurrentPredictor(nn.Module):
    """Official ICCR recurrent baselines: raw tokens (index token as z * 1_E)."""

    def __init__(self, family, n_layer, n_embd):
        super().__init__()
        cls = {"lstm": nn.LSTM, "gru": nn.GRU, "rnn": nn.RNN}[family]
        self._backbone = cls(input_size=DIMS, hidden_size=n_embd, num_layers=n_layer, batch_first=True,
                             dropout=0.0, bidirectional=False)
        self._read_out = nn.Linear(n_embd, DIMS)

    def forward(self, x, y, z, x_cf):
        b, n, d = x.shape
        xy = torch.stack([x, y], dim=2).reshape(b, 2 * n, d)
        zt = z.to(x.dtype).view(b, 1, 1).expand(b, 1, d)
        out, _ = self._backbone(torch.cat([xy, zt, x_cf.unsqueeze(1)], dim=1))
        return self._read_out(out[:, -1])


def build_module(cfg: dict, n_pos: int = MIN_POSITIONS + 1, n_z: int = MAX_POINTS) -> nn.Module:
    if cfg["family"] in TRANSFORMER_FAMILIES:
        return TransformerPredictor(cfg["family"], cfg["n_layer"], cfg["n_head"], cfg["n_embd"], n_pos, n_z)
    return RecurrentPredictor(cfg["family"], cfg["n_layer"], cfg["n_embd"])


def count_params(module: nn.Module) -> int:
    return int(sum(p.numel() for p in module.parameters()))


REFERENCE_PARAMS = count_params(build_module(REFERENCE_SHAPE))


# ----------------------------------------------------------------------------- loading + checks
class SubmissionError(Exception):
    pass


def _int_field(cfg: dict, key: str, lo: int, hi: int) -> int:
    val = cfg.get(key)
    if isinstance(val, bool) or not isinstance(val, int) or not (lo <= val <= hi):
        raise SubmissionError(f"config.{key} must be an integer in [{lo}, {hi}], got {val!r}")
    return val


def _read_config(path: Path) -> dict:
    if not path.is_file():
        raise SubmissionError(f"missing {path.name}")
    try:
        raw = json.loads(path.read_text())
    except Exception as exc:  # noqa: BLE001
        raise SubmissionError(f"unreadable config.json: {exc!r}") from None
    if not isinstance(raw, dict):
        raise SubmissionError("config.json must be an object")
    family = raw.get("family")
    if family not in ALL_FAMILIES:
        raise SubmissionError(f"config.family must be one of {list(ALL_FAMILIES)}, got {family!r}")
    cfg = {"family": family,
           "n_layer": _int_field(raw, "n_layer", 1, 64),
           "n_embd": _int_field(raw, "n_embd", 1, 4096)}
    if family in TRANSFORMER_FAMILIES:
        cfg["n_head"] = _int_field(raw, "n_head", 1, 64)
        if cfg["n_embd"] % cfg["n_head"]:
            raise SubmissionError("config.n_embd must be divisible by config.n_head")
    else:
        cfg["n_head"] = raw.get("n_head") if isinstance(raw.get("n_head"), int) else None
    return cfg


def _read_state(path: Path) -> dict:
    if not path.is_file():
        raise SubmissionError(f"missing {path.name}")
    if path.stat().st_size > MAX_FILE_BYTES:
        raise SubmissionError(f"{path.name} larger than {MAX_FILE_BYTES} bytes")
    try:
        obj = torch.load(str(path), map_location="cpu", weights_only=True)
    except Exception as exc:  # noqa: BLE001 - includes pickles that try to run code
        raise SubmissionError(f"model.pt could not be loaded as plain tensors: {type(exc).__name__}: "
                              f"{str(exc)[:200]}") from None
    if isinstance(obj, dict) and isinstance(obj.get("model_state_dict"), dict):
        obj = obj["model_state_dict"]
    if not isinstance(obj, dict) or not obj or not all(isinstance(v, torch.Tensor) for v in obj.values()):
        raise SubmissionError("model.pt must hold a state dict of tensors (optionally under 'model_state_dict')")
    return obj


def _ignorable(key: str, family: str) -> bool:
    if key.startswith(_IGNORABLE_PREFIXES) or key.endswith(_IGNORABLE_SUFFIXES):
        return True
    return family == "gpt2_mlp" and ".ln_2." in key


def check_slot_constraint(slot: str, cfg: dict) -> None:
    spec = SLOTS[slot]
    if cfg["family"] not in spec["families"]:
        raise SubmissionError(f"slot {slot} requires family in {list(spec['families'])}, got {cfg['family']}")
    for key in ("n_layer", "n_head"):
        if key in spec and cfg[key] != spec[key]:
            raise SubmissionError(f"slot {slot} requires {key}={spec[key]}, got {cfg[key]}")
    if "max_embd" in spec and cfg["n_embd"] > spec["max_embd"]:
        raise SubmissionError(f"slot {slot} requires n_embd <= {spec['max_embd']}, got {cfg['n_embd']}")


def load_submission(root: Path, slot: str):
    folder = root / slot
    if not folder.is_dir():
        raise SubmissionError(f"no submission folder {folder}")
    cfg = _read_config(folder / "config.json")
    check_slot_constraint(slot, cfg)
    state = _read_state(folder / "model.pt")
    n_pos = n_z = None
    if cfg["family"] in TRANSFORMER_FAMILIES:
        wpe, zemb = state.get("_backbone.wpe.weight"), state.get("_z_embed.weight")
        if wpe is None or zemb is None or wpe.dim() != 2 or zemb.dim() != 2:
            raise SubmissionError("missing _backbone.wpe.weight or _z_embed.weight")
        n_pos, n_z = int(wpe.shape[0]), int(zemb.shape[0])
        if not (MIN_POSITIONS <= n_pos <= 1024) or not (MAX_POINTS <= n_z <= 1024):
            raise SubmissionError(f"position table must have 102..1024 rows and index table 50..1024 rows, "
                                  f"got {n_pos} and {n_z}")
    if _estimate_params(cfg, n_pos or 0, n_z or 0) > 64 * REFERENCE_PARAMS:
        raise SubmissionError("model far larger than any allowed slot")
    module = build_module(cfg, n_pos=n_pos, n_z=n_z) if n_pos else build_module(cfg)
    n_params = count_params(module)
    if SLOTS[slot].get("max_params") == "reference" and n_params > REFERENCE_PARAMS:
        raise SubmissionError(f"{n_params} parameters exceed the budget of {REFERENCE_PARAMS} "
                              f"(paper STANDARD model: 12 layers, 8 heads, width 256)")
    expected = module.state_dict()
    for key, ref in expected.items():
        got = state.get(key)
        if got is None:
            raise SubmissionError(f"missing weight {key}")
        if tuple(got.shape) != tuple(ref.shape):
            raise SubmissionError(f"weight {key} has shape {tuple(got.shape)}, expected {tuple(ref.shape)}")
        if not got.is_floating_point() or not bool(torch.isfinite(got).all()):
            raise SubmissionError(f"weight {key} is not a finite floating-point tensor")
    extra = sorted(k for k in state if k not in expected and not _ignorable(k, cfg["family"]))
    if extra:
        raise SubmissionError(f"unexpected weights for family {cfg['family']}: {extra[:5]}")
    module.load_state_dict({k: state[k].to(torch.float64) for k in expected}, strict=True)
    module = module.to(torch.float64).eval()
    info = dict(cfg, n_params=n_params, n_positions=n_pos, n_index=n_z)
    return module, info


def _estimate_params(cfg: dict, n_pos: int, n_z: int) -> int:
    d, layers = cfg["n_embd"], cfg["n_layer"]
    if cfg["family"] in TRANSFORMER_FAMILIES:
        return layers * 12 * d * d + (n_pos + n_z + 12) * d
    return layers * 4 * 2 * d * (d + DIMS)


def _batch_size(info: dict) -> int:
    length = MIN_POSITIONS
    heads = info.get("n_head") or 1
    per_sample = 8 * (4 * heads * length * length + 16 * length * info["n_embd"])
    return int(max(8, min(512, 1.5e9 // per_sample)))


def predict(module: nn.Module, inputs: dict, device: str, batch: int = 512) -> np.ndarray:
    module = module.to(device)
    out = []
    with torch.inference_mode():
        for s in range(0, N_PROMPTS, batch):
            sl = slice(s, s + batch)
            pred = module(_to_tensor(inputs["x"][sl]).to(device), _to_tensor(inputs["y"][sl]).to(device),
                          _to_tensor(inputs["z"][sl], torch.long).to(device),
                          _to_tensor(inputs["x_cf"][sl]).to(device))
            out.append(_to_numpy(pred))
    module.to("cpu")
    return np.concatenate(out, axis=0)


# ----------------------------------------------------------------------------- baselines + metrics
def ols_predictions(inputs: dict) -> np.ndarray:
    x, y, z, x_cf = inputs["x"], inputs["y"], inputs["z"], inputs["x_cf"]
    xc = x - x.mean(axis=1, keepdims=True)
    yc = y - y.mean(axis=1, keepdims=True)
    slope = (xc * yc).sum(axis=1) / np.maximum((xc ** 2).sum(axis=1), 1e-8)
    idx = np.arange(len(z))
    return y[idx, z] + slope * (x_cf - x[idx, z])


def _sig(v: float) -> float:
    return float(f"{v:.7g}")


def summarize(per_prompt: np.ndarray, cap: float) -> dict:
    mse = float(per_prompt.mean())
    if not math.isfinite(mse) or mse > cap:
        mse = cap
    return {"mse": _sig(mse), "log_mse": _sig(math.log(max(mse, 1e-300)))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--submission_root", type=Path, required=True)
    ap.add_argument("--output_json", type=Path, required=True)
    ap.add_argument("--details_json", type=Path, default=None)
    ap.add_argument("--dump_losses", type=Path, default=None, help="optional: per-prompt losses (npz) for analysis")
    ap.add_argument("--slots", type=lambda s: [x for x in s.split(",") if x], default=None,
                    help="analysis only: score only these slots (the others get the worst value but do not "
                         "fail the run); the grader never passes this")
    args = ap.parse_args()

    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[hidden test] device={device} torch={torch.__version__} numpy={np.__version__} "
          f"root={args.submission_root}", flush=True)
    needed = sorted({s for e in EXPERIMENTS.values() for s in list(e["slots"].values()) +
                     [b[1] for b in e["baselines"].values()]})
    inputs = {name: prompt_inputs(name) for name in needed}

    # 1. which prompt sets each slot is scored on
    slot_sets = {}
    for exp in EXPERIMENTS.values():
        for slot, set_name in exp["slots"].items():
            slot_sets.setdefault(slot, set()).add(set_name)
    # A run is all-or-nothing: if any slot is missing, unreadable, violates its
    # architecture constraint or yields impossible (non-finite / misshaped)
    # predictions, the whole run is failed and every slot of every experiment
    # gets the worst value. (Slots skipped with --slots are analysis-only.)
    # 1a. load and check every slot before any inference
    preds, status, modules = {}, {}, {}
    for slot in sorted(slot_sets):
        if args.slots and slot not in args.slots:
            status[slot] = {"status": "not_evaluated", "reason": "not selected with --slots (analysis mode)"}
            continue
        try:
            modules[slot], info = load_submission(args.submission_root, slot)
            status[slot] = dict(info, status="ok")
        except SubmissionError as exc:
            status[slot] = {"status": "failed", "reason": str(exc)}
        except Exception as exc:  # noqa: BLE001 - any crash on a submission fails the run
            status[slot] = {"status": "failed", "reason": f"{type(exc).__name__}: {str(exc)[:300]}"}
        print(f"[hidden test] {slot}: {status[slot].get('status')} {status[slot].get('reason', '')}", flush=True)

    # 1b. predictions (no targets exist yet); skipped once the run has failed
    for slot in sorted(modules):
        if any(st["status"] == "failed" for st in status.values()):
            break
        try:
            for set_name in sorted(slot_sets[slot]):
                p = predict(modules[slot], inputs[set_name], device, _batch_size(status[slot]))
                if p.shape != (N_PROMPTS, DIMS) or not np.isfinite(p).all():
                    raise SubmissionError(f"non-finite or misshaped predictions on {set_name}")
                preds[(slot, set_name)] = p
        except Exception as exc:  # noqa: BLE001
            status[slot] = {"status": "failed", "reason": f"{type(exc).__name__}: {str(exc)[:300]}"}
            print(f"[hidden test] {slot}: failed at inference: {status[slot]['reason']}", flush=True)
        modules[slot] = None
    failed_slots = {s: st.get("reason") for s, st in status.items() if st["status"] == "failed"}
    run_failed = bool(failed_slots)
    if run_failed:
        print(f"[hidden test] RUN FAILED ({len(failed_slots)} slot(s)): every scored metric gets its worst value",
              flush=True)

    # 2. targets, rebuilt from the secret now that every prediction exists
    targets = {name: counterfactual_targets(name) for name in needed}
    worst = {name: float(((targets[name] - targets[name].mean()) ** 2).mean()) for name in needed}

    # 3. every scored number, recomputed here
    results, details, dumps = {}, {}, {}
    for exp_name, exp in EXPERIMENTS.items():
        res, det = {}, {}
        for slot, set_name in exp["slots"].items():
            if (slot, set_name) in preds:
                per = ((preds[(slot, set_name)] - targets[set_name]) ** 2).mean(axis=1)
                res[slot] = summarize(per, worst[set_name])
                det[slot] = {"status": "ok", "bootstrap_se_mse": _sig(float(per.std(ddof=1) / math.sqrt(len(per)))),
                             "uncapped_mse": _sig(float(per.mean()))}
                dumps[f"{exp_name}/{slot}"] = per
                if run_failed:
                    res[slot] = summarize(np.array([worst[set_name]]), worst[set_name])
                    det[slot]["status"] = "scored_as_failed_run"
            else:
                res[slot] = summarize(np.array([worst[set_name]]), worst[set_name])
                st = status[slot]["status"]
                det[slot] = {"status": "not_run_after_run_failure" if st == "ok" else st,
                             "reason": status[slot].get("reason")}
        for base, (kind, set_name) in exp["baselines"].items():
            if kind == "constant":
                per = ((targets[set_name] - targets[set_name].mean()) ** 2).mean(axis=1)
            else:
                per = ((ols_predictions(inputs[set_name]) - targets[set_name]) ** 2).mean(axis=1)
            res[base] = summarize(per, worst[set_name])
            dumps[f"{exp_name}/{base}"] = per
        results[exp_name] = {"results": res}
        details[exp_name] = det

    out = {"experiments": results}
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(out, indent=2) + "\n")
    if args.details_json is not None:
        meta = {"slice": "test", "n_prompts": N_PROMPTS, "device": device, "torch": torch.__version__,
                "numpy": np.__version__, "python": platform.python_version(), "seconds": round(time.time() - t0, 1),
                "reference_param_budget": REFERENCE_PARAMS, "run_status": "failed" if run_failed else "ok",
                "failed_slots": failed_slots, "slots": status, "experiments": details,
                "failure_value_mse": {k: _sig(v) for k, v in worst.items()}}
        args.details_json.parent.mkdir(parents=True, exist_ok=True)
        args.details_json.write_text(json.dumps(meta, indent=2) + "\n")
    if args.dump_losses is not None:
        args.dump_losses.parent.mkdir(parents=True, exist_ok=True)
        with open(args.dump_losses, "wb") as fh:
            np.savez(fh, **{k.replace("/", "__"): v for k, v in dumps.items()})
    print(json.dumps(out, indent=2))
    print(f"[hidden test] done in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
