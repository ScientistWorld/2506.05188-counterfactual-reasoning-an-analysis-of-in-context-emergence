#!/bin/bash
# Install Python packages into the container overlay.
#
# This script is run by the system on the login node (which has internet)
# inside the container with a persistent overlay. Changes persist across
# job submissions without rebuilding the container.

set -euo pipefail

UV_BIN="$(command -v uv)"
PY_BIN="${PY_BIN:-$(command -v python || command -v python3 || true)}"

if [ -z "${UV_BIN}" ]; then
    echo "uv is required during environment setup but was not found on PATH." >&2
    exit 1
fi

if [ -z "${PY_BIN}" ] || [ ! -x "${PY_BIN}" ]; then
    echo "A Python interpreter is required in the base container but was not found." >&2
    exit 1
fi

have_all_packages() {
    "${PY_BIN}" - <<'PY'
import importlib.util
import sys

mods = [
    "funcy",
    "munch",
    "numpy",
    "pandas",
    "quinine",
    "scipy",
    "torch",
    "tqdm",
    "transformers",
    "wandb",
    "yaml",
]
missing = [m for m in mods if importlib.util.find_spec(m) is None]
sys.exit(1 if missing else 0)
PY
}

if have_all_packages; then
    echo "Required Python packages already installed in overlay."
    exit 0
fi

echo "Using base-image Python at ${PY_BIN}"
echo "Installing runtime Python packages for the official ICCR code..."
"${UV_BIN}" pip install --system \
  "funcy==2.0" \
  "munch==4.0.0" \
  "numpy==1.26.4" \
  "pandas==2.2.3" \
  "protobuf==3.20.3" \
  "PyYAML==6.0.2" \
  "quinine==0.3.0" \
  "scipy==1.11.4" \
  "tqdm==4.67.1" \
  "transformers==4.17.0" \
  "wandb==0.16.6"

echo "Packages installed successfully."
