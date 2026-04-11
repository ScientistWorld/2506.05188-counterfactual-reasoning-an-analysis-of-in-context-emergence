#!/bin/bash
# Convenience evaluation job: rebuild the active score suite from the
# corrected checkpoints expected by scripts/run.sh.
set -e
cd /home/user

export PYTHONPATH=/home/user:$PYTHONPATH

echo "[$(date)] GPU evaluation starting..."
echo "torch $(python3 -c 'import torch; print(torch.__version__)')"
echo "CUDA $(python3 -c 'import torch; print(torch.cuda.is_available())')"

bash /home/user/scripts/evaluate.sh
echo "[$(date)] Evaluation complete!"
