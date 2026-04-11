#!/bin/bash
# Install Python packages into the container overlay.
#
# This script is run by the system on the login node (which has internet)
# inside the container with a persistent overlay. Changes persist across
# job submissions without rebuilding the container.

set -e

# Check if packages already exist in overlay.
# PyTorch comes from the base container; setup.sh only installs the lighter
# Python dependencies needed by the reproduction code and vendored reference.
if python3 - <<'PY'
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
then
    echo "Required Python packages already installed in overlay."
    exit 0
fi

# Fail fast if the base image does not provide torch; installing GPU torch via
# setup.sh has been unreliable and is intentionally avoided.
python3 - <<'PY'
import importlib.util
import sys
if importlib.util.find_spec("torch") is None:
    raise SystemExit("Base container is missing torch; check environment/container.def.")
PY

# Install the remaining Python packages directly via uv pip.
echo "Installing Python packages via uv pip..."
if command -v uv >/dev/null 2>&1; then
    uv pip install --system numpy scipy transformers pandas funcy tqdm matplotlib seaborn pyyaml munch
else
    python3 -m pip install numpy scipy transformers pandas funcy tqdm matplotlib seaborn pyyaml munch
fi
echo "Packages installed successfully."
