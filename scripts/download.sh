#!/bin/bash
# Download all datasets, pretrained models, and external resources needed by
# this environment.
#
# Estimated total download size: 0 MB
# This paper uses SYNTHETIC data only — all data is generated procedurally at
# runtime. No external datasets or pretrained models are required before
# running the method.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

cd "${REPO_ROOT}"
mkdir -p data/downloads

echo "No external downloads required."
echo "The benchmark data is generated procedurally at runtime."
echo "The official ICCR implementation is vendored under method/iccr/."
