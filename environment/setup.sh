#!/bin/bash
# Install Python packages into the container overlay.
#
# This script is run by the system on the login node (which has internet)
# inside the container with a persistent overlay. Changes persist across
# job submissions without rebuilding the container.
#
# IMPORTANT: GPFS filesystem has issues with direct uv pip install (binary corruption).
# We use a tarball approach: packages are extracted from a pre-built tarball
# stored at /home/user/packages/pylocal.tar (created on the host login node).
# If the tarball exists on the host, extract it to the overlay.
# Otherwise, fall back to uv pip install.

set -e

# Check if packages already exist in overlay
if [ -d "/home/user/packages/torch" ]; then
    echo "Packages already extracted in /home/user/packages"
    exit 0
fi

# Check if tarball exists on host (bind-mounted at /home/user)
if [ -f "/home/user/packages/pylocal.tar" ]; then
    echo "Extracting packages from tarball..."
    mkdir -p /home/user/packages
    tar -xf /home/user/packages/pylocal.tar -C /home/user/packages/
    echo "Packages extracted successfully."
    exit 0
fi

# Fall back to uv pip install (may have issues on some GPFS setups)
echo "No tarball found, falling back to uv pip install..."
uv pip install --system torch numpy scipy transformers pandas wandb funcy tqdm
echo "Packages installed via uv pip."
