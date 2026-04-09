#!/bin/bash
# Install Python packages into the container overlay.
#
# This script is run by the system on the login node (which has internet)
# inside the container with a persistent overlay. Changes persist across
# job submissions without rebuilding the container.

set -e

# Check if packages already exist in overlay
if python3 - <<'PY'
import importlib.util
import sys
mods = ["torch", "numpy", "scipy", "transformers", "pandas", "funcy", "tqdm"]
missing = [m for m in mods if importlib.util.find_spec(m) is None]
sys.exit(1 if missing else 0)
PY
then
    echo "Required Python packages already installed in overlay."
    exit 0
fi

# Install packages directly via uv pip (fast, reliable)
echo "Installing Python packages via uv pip..."
if command -v uv >/dev/null 2>&1; then
    uv pip install --system torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
    uv pip install --system numpy scipy transformers pandas funcy tqdm
else
    python3 -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
    python3 -m pip install numpy scipy transformers pandas funcy tqdm
fi
echo "Packages installed successfully."
