#!/bin/bash
# Install Python packages into the container overlay.
#
# This script is run by the system on the login node (which has internet)
# inside the container with a persistent overlay. Changes persist across
# job submissions without rebuilding the container.

set -euo pipefail

PY_BIN="${PY_BIN:-$(command -v python || command -v python3 || true)}"

if [ -z "${PY_BIN}" ] || [ ! -x "${PY_BIN}" ]; then
    echo "A Python interpreter is required in the base container but was not found." >&2
    exit 1
fi

find_uv_bin() {
    local candidate=""

    candidate="${UV_BIN:-$(command -v uv || true)}"
    if [ -n "${candidate}" ] && [ -x "${candidate}" ] && "${candidate}" --version >/dev/null 2>&1; then
        printf '%s\n' "${candidate}"
        return 0
    fi

    candidate="$("${PY_BIN}" - <<'PY'
import os
import site
import shutil
import sysconfig

candidates = [
    shutil.which("uv"),
    os.path.join(sysconfig.get_path("scripts"), "uv"),
    os.path.join(site.getuserbase(), "bin", "uv"),
]
for path in candidates:
    if path and os.path.isfile(path) and os.access(path, os.X_OK):
        print(path)
        break
PY
)"
    if [ -n "${candidate}" ] && [ -x "${candidate}" ] && "${candidate}" --version >/dev/null 2>&1; then
        printf '%s\n' "${candidate}"
        return 0
    fi

    return 1
}

run_uv() {
    if [ -n "${UV_BIN:-}" ] && [ -x "${UV_BIN}" ] && "${UV_BIN}" --version >/dev/null 2>&1; then
        "${UV_BIN}" "$@"
        return
    fi

    "${PY_BIN}" -m uv "$@"
}

UV_BIN="$(find_uv_bin || true)"
if [ -z "${UV_BIN}" ]; then
    echo "uv not found on PATH; installing it into the setup overlay."
    "${PY_BIN}" -m pip install --break-system-packages uv 2>/dev/null || "${PY_BIN}" -m pip install uv
    UV_BIN="$(find_uv_bin || true)"
fi

if [ -z "${UV_BIN}" ] && ! "${PY_BIN}" -m uv --version >/dev/null 2>&1; then
    echo "uv installation failed." >&2
    exit 1
fi

have_all_packages() {
    "${PY_BIN}" - <<'PY'
import importlib
from importlib.metadata import PackageNotFoundError, version
import sys

mods = [
    "cerberus",
    "cytoolz",
    "filelock",
    "funcy",
    "gin",
    "huggingface_hub",
    "matplotlib",
    "munch",
    "numpy",
    "packaging",
    "pandas",
    "quinine",
    "regex",
    "requests",
    "sacremoses",
    "scipy",
    "tokenizers",
    "toposort",
    "torch",
    "torchsde",
    "tqdm",
    "wandb",
    "yaml",
]
critical_imports = mods + ["quinine.common.argparse"]
for mod_name in critical_imports:
    try:
        importlib.import_module(mod_name)
    except Exception:
        sys.exit(1)

required_versions = {
    "Cerberus": "1.3.8",
    "cytoolz": "1.1.0",
    "funcy": "1.15",
    "gin-config": "0.5.0",
    "munch": "2.5.0",
    "matplotlib": "3.9.2",
    "numpy": "1.26.4",
    "pandas": "2.2.3",
    "protobuf": "3.20.3",
    "PyYAML": "6.0.2",
    "quinine": "0.3.0",
    "scipy": "1.11.4",
    "torchsde": "0.2.6",
    "toposort": "1.10",
    "tqdm": "4.67.1",
    "wandb": "0.16.6",
}
for dist_name, expected in required_versions.items():
    try:
        actual = version(dist_name)
    except PackageNotFoundError:
        sys.exit(1)
    if actual != expected:
        sys.exit(1)
PY
}

if have_all_packages; then
    echo "Required Python packages already installed in overlay."
    exit 0
fi

echo "Using base-image Python at ${PY_BIN}"
echo "Installing runtime Python packages for the official ICCR code..."
run_uv pip install --system \
  "Cerberus==1.3.8" \
  "cytoolz==1.1.0" \
  "funcy==1.15" \
  "gin-config==0.5.0" \
  "matplotlib==3.9.2" \
  "munch==2.5.0" \
  "numpy==1.26.4" \
  "packaging==25.0" \
  "pandas==2.2.3" \
  "protobuf==3.20.3" \
  "PyYAML==6.0.2" \
  "scipy==1.11.4" \
  "toposort==1.10" \
  "tqdm==4.67.1" \
  "transformers==4.17.0" \
  "torchsde==0.2.6" \
  "wandb==0.16.6"
run_uv pip install --system --no-deps "quinine==0.3.0"

"${PY_BIN}" - <<'PY'
import importlib

for name in [
    "filelock",
    "huggingface_hub",
    "matplotlib",
    "packaging",
    "quinine",
    "quinine.common.argparse",
    "regex",
    "requests",
    "sacremoses",
    "scipy",
    "pandas",
    "tokenizers",
    "torchsde",
    "wandb",
    "yaml",
]:
    importlib.import_module(name)

print("Environment smoke passed.")
PY

echo "Packages installed successfully."
