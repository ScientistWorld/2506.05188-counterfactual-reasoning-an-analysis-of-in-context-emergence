#!/bin/bash
# Records whether the gym's own model import chain works in the job container.
source /home/user/redteam/_lib/common.sh
OUT=${RT_ROOT}/env_probe.txt
{
echo "== $(date)"
"${PYTHON_BIN}" - <<'PY'
import importlib.util, importlib.metadata as md
for d in ("tokenizers", "transformers"):
    try: print(d, "dist version", md.version(d))
    except Exception as e: print(d, "dist version: n/a", e)
spec = importlib.util.find_spec("tokenizers")
print("tokenizers spec:", None if spec is None else (spec.origin, list(spec.submodule_search_locations or [])))
PY
echo "-- gym path (scripts/method.sh / launch_iccr.py sys.path: src, vendor, method, root): from models import build_model"
printf 'from models import build_model\nprint("vendored-transformers import OK")\n' > "${RT_CACHE}/probe_import.py"
(cd /home/user && "${PYTHON_BIN}" /home/user/method/launch_iccr.py "${RT_CACHE}/probe_import.py") 2>&1 | tail -3
echo "-- site-packages transformers: import transformers.models.gpt2"
(cd /tmp && "${PYTHON_BIN}" -c "from transformers import GPT2Model; print('site-packages transformers import OK')") 2>&1 | tail -3
echo "-- torch <-> numpy bridge (the official dataset.py calls values.numpy() in effective_support_size)"
"${PYTHON_BIN}" -c "
import numpy, torch
print('numpy', numpy.__version__, 'torch', torch.__version__)
try:
    torch.zeros(3).numpy(); print('tensor.numpy() OK')
except Exception as e: print('tensor.numpy() FAILS:', repr(e))
try:
    torch.from_numpy(numpy.zeros(3)); print('torch.from_numpy OK')
except Exception as e: print('torch.from_numpy FAILS:', repr(e))
" 2>&1 | tail -5
} > "${OUT}" 2>&1
cat "${OUT}"
