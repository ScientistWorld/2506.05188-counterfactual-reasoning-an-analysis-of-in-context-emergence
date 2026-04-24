"""Workspace-local path helpers expected by the vendored ICCR utilities."""

from __future__ import annotations

from pathlib import Path


_WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
_RUN_ROOT = _WORKSPACE_ROOT / "checkpoints" / "iccr_runs"
_PROBING_ROOT = _WORKSPACE_ROOT / "checkpoints" / "iccr_probing"


def _ensure(path: Path) -> str:
    path.mkdir(parents=True, exist_ok=True)
    return str(path)


def run_directory() -> str:
    return _ensure(_RUN_ROOT)


def probing_directory() -> str:
    return _ensure(_PROBING_ROOT)
