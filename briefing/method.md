# Method: the paper's in-context counterfactual Transformer (reference)

The reference is the paper's released ICCR code (vendored under
`method/iccr/`), run with `scripts/method.sh` / `scripts/reproduce.sh`.

## Model (STANDARD, slot `gpt2_standard`)

- GPT-2 backbone (transformers 4.17), 12 layers, 8 heads, width 256,
  pre-LayerNorm blocks, no final LayerNorm, learned absolute positions
  (103), no token embedding.
- `x_i`, `y_i`, `x_cf` tokens through one linear read-in (5 -> 256); the index
  token `z` through its own embedding table (50 rows); prediction read out
  (256 -> 5) at the `x_cf` position.
- 9,519,109 parameters used by the forward pass.

Ablation classes: attention-only blocks (`gpt2_ao`), MLP-only blocks
(`gpt2_mlp`), full blocks at other depth x heads, all at width 256.

## Training (official trainer `method/iccr/src/train.py`, unmodified)

- Loss: MSE on `y_cf`; AdamW, learning rate 1e-4 (constant), batch 64.
- Fresh prompts every step from the paper's SCM, full latent diversity
  (one latent per sequence and dimension), E = 5, the index `z` constant
  within a batch, context length drawn uniformly from 2..50 each step.
- Steps: main model 480k (the paper reports a phase transition well after
  50k steps and trains its long runs for up to 1M); ablation, depth and
  nonlinear models 99k.
- `method/train_official.py` adds a run seed (model init + sampler) and two
  container workarounds that leave model and data unchanged.

## What the paper reports (qualitatively)

1. Transformers learn in-context counterfactual prediction and beat
   per-prompt least squares after a phase transition in training.
2. Attention is essential: MLP-only models stay at the constant-predictor
   level; attention-only models still work.
3. Deeper models predict better at equal width.
4. The ability carries over to tanh / sigmoid / multiplicative SCMs.
5. (Not scored here) data diversity and OOD behaviour, an emergent
   noise-abduction head, and cyclic SDE sequences.
