#!/bin/bash
# Install Python packages into the container overlay.
#
# This script is run by the system on the login node (which has internet)
# inside the container with a persistent overlay. Changes persist across
# job submissions without rebuilding the container.

set -euo pipefail

PY_ROOT=/usr/local/uvpython
PY_BIN="${PY_ROOT}/bin/python3.10"
UV_BIN="$(command -v uv)"

if [ -z "${UV_BIN}" ]; then
    echo "uv is required during environment setup but was not found on PATH." >&2
    exit 1
fi

have_all_packages() {
    [ -x "${PY_BIN}" ] || return 1
    "${PY_BIN}" - <<'PY'
import importlib.util
import sys
mods = [
    "torch",
    "numpy",
    "scipy",
    "transformers",
    "pandas",
    "funcy",
    "tqdm",
    "matplotlib",
    "seaborn",
    "yaml",
    "munch",
]
missing = [m for m in mods if importlib.util.find_spec(m) is None]
sys.exit(1 if missing else 0)
PY
}

if have_all_packages; then
    echo "Required Python packages already installed in overlay."
    exit 0
fi

echo "Installing managed Python 3.10 via uv..."
"${UV_BIN}" python install 3.10 --install-dir "${PY_ROOT}" --force

if [ ! -x "${PY_BIN}" ]; then
    echo "Managed Python was not installed at ${PY_BIN}." >&2
    exit 1
fi

ln -sf "${PY_BIN}" /usr/local/bin/python3
ln -sf "${PY_BIN}" /usr/local/bin/python

# Install PyTorch first from the direct CUDA wheel to avoid the split
# nvidia-* dependency stack that previously failed under uv's system install.
echo "Installing PyTorch from direct CUDA wheel..."
"${UV_BIN}" pip install --python "${PY_BIN}" \
  "https://download.pytorch.org/whl/cu121/torch-2.5.1%2Bcu121-cp310-cp310-linux_x86_64.whl"

echo "Installing remaining Python packages..."
"${UV_BIN}" pip install --python "${PY_BIN}" \
  numpy scipy transformers pandas funcy tqdm matplotlib seaborn pyyaml munch

echo "Packages installed successfully."
