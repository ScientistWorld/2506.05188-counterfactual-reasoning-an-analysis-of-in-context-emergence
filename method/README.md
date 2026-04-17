# Method Code

This directory contains the reproduced paper method for ICCR.

The active implementation is the vendored official ICCR release under
`method/iccr/`, launched through:

- `method/launch_iccr.py`
- `method/iccr_eval_official.py`
- `method/iccr_eval_context_sweep.py`
- `scripts/method.sh`
- `scripts/run.sh`

Older simplified scaffold scripts were removed so future runs do not confuse a
toy reimplementation with the paper's released training and evaluation path.
