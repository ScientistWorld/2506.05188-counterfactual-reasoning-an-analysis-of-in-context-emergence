#!/bin/bash
# Install Python packages into the container overlay.
#
# This script is run by the system on the login node (which has internet)
# inside the container with a persistent overlay. Changes persist across
# job submissions without rebuilding the container.
#
# Put ALL pip installs here, NOT in container.def.
# Only use container.def for the base Docker image and apt-get packages.
#
# IMPORTANT: Install into the SYSTEM Python, not a virtual environment.
# The overlay may be recreated on container rebuilds — a venv inside
# it will be lost and all subsequent jobs will fail.
# Use: uv pip install --system <packages>
# Do not create a venv (python -m venv, virtualenv, etc.).

set -e

# Core ML dependencies
uv pip install --system torch numpy scipy transformers pandas wandb funcy tqdm

# Note: quinine/pyhocon are optional. If needed, we use funcy-based config parsing.
# The paper code uses quinine but we can use a simpler config approach.
