# Method Code

The reproduced method is the paper's released ICCR code, vendored unmodified
under `method/iccr/` (training: `method/iccr/src/train.py`, models:
`method/iccr/src/models.py`, data: `method/iccr/src/dataset.py`), with the
transformers 4.17 version it was written for under `method/vendor/`.

- `method/train_official.py`: launches the official `train.py` with a run seed
  (model init + data sampler), GPU pinning, and two container workarounds that
  do not change the model or the data (see its docstring).
- `method/export_submission.py`: writes a trained run (`state.pt` +
  `config.yaml`) to a submission slot `checkpoints/submission/<slot>/`
  (`config.json` + `model.pt`), the format the evaluators read.
- `scripts/method.sh`: train one model (fixed step target, resumable) and
  export it.
- `scripts/reproduce.sh`: the end-to-end reference (all 12 slots, then the
  train-slice and hidden-test evaluations).
- `method/directories.py`: path helpers the vendored code imports.
