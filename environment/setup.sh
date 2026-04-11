#!/bin/bash
# Install Python packages into the container overlay.
#
# This script is run by the system on the login node (which has internet)
# inside the container with a persistent overlay. Changes persist across
# job submissions without rebuilding the container.

set -e

# Check if packages already exist in overlay.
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

# Install PyTorch first from the direct CUDA wheel to avoid pulling the
# split nvidia-* dependency stack that previously failed in setup.
echo "Installing PyTorch from direct CUDA wheel..."
python3 -m pip install \
  "https://download.pytorch.org/whl/cu121/torch-2.5.1%2Bcu121-cp310-cp310-linux_x86_64.whl"

# Install the remaining Python packages.
echo "Installing remaining Python packages..."
python3 -m pip install numpy scipy transformers pandas funcy tqdm matplotlib seaborn pyyaml munch
echo "Packages installed successfully."
