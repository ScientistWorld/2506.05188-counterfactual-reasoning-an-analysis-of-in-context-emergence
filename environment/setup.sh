#!/bin/bash
# Install Python packages into the container overlay.
#
# This script is run by the system on the login node (which has internet)
# inside the container with a persistent overlay. Changes persist across
# job submissions without rebuilding the container.

set -e

# Check if packages already exist in overlay
if [ -d "/usr/local/lib/python3.12/dist-packages/torch" ]; then
    echo "Packages already installed in overlay (torch found at /usr/local/lib/python3.12/dist-packages/torch)"
    exit 0
fi

# Install packages directly via uv pip (fast, reliable)
echo "Installing Python packages via uv pip..."
uv pip install --system torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
uv pip install --system numpy scipy transformers pandas funcy tqdm
echo "Packages installed successfully."
