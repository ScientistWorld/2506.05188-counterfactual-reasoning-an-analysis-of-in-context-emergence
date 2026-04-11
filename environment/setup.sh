#!/bin/bash
# Install Python packages into the container overlay.
#
# This script is run by the system on the login node (which has internet)
# inside the container with a persistent overlay. Changes persist across
# job submissions without rebuilding the container.

set -euo pipefail

UV_BIN="$(command -v uv)"
PY_INSTALL_DIR=/usr/local/uvpython

if [ -z "${UV_BIN}" ]; then
    echo "uv is required during environment setup but was not found on PATH." >&2
    exit 1
fi

find_installed_python() {
    local candidate
    for candidate in \
        "${PY_INSTALL_DIR}"/cpython-*/bin/python3.10 \
        "${PY_INSTALL_DIR}"/python3.10*/bin/python3.10 \
        "${PY_INSTALL_DIR}"/bin/python3.10; do
        if [ -x "${candidate}" ]; then
            echo "${candidate}"
            return 0
        fi
    done
    return 1
}

have_all_packages() {
    local py_bin
    py_bin="$(find_installed_python || true)"
    [ -n "${py_bin}" ] || return 1
    [ -x "${py_bin}" ] || return 1
    "${py_bin}" - <<'PY'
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
mkdir -p "${PY_INSTALL_DIR}"
"${UV_BIN}" python install 3.10 --install-dir "${PY_INSTALL_DIR}" --force

PY_BIN="$(find_installed_python || true)"

if [ -z "${PY_BIN}" ] || [ ! -x "${PY_BIN}" ]; then
    echo "Managed Python could not be located after uv install." >&2
    exit 1
fi

echo "Using managed Python at ${PY_BIN}"

mkdir -p /usr/local/bin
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
