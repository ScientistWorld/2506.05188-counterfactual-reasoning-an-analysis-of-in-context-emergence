# Scientist Constraints

## Model
The scientist must use the implemented CounterfactualTransformer architecture (method/model.py):
- Token embedding → positional embedding → N transformer layers → LayerNorm → linear readout
- **Variant "standard"**: Pre-norm GPT-2 blocks (attention + MLP) — the proposed method
- **Variant "ao"**: Attention-only blocks (no MLP) — allowed as an ablation
- **Variant "mlp"**: MLP-only per position (no attention) — used as a baseline constraint

Allowed modifications:
- Change n_layer (number of transformer layers)
- Change n_head (number of attention heads)
- Change d_model (embedding dimension)
- Change n_dims (embedding dimension of the problem, default 5)

NOT allowed:
- Pretrained weights from external models
- Ensemble of multiple models
- Switching to fundamentally different architectures (RNNs, LSTMs, etc.)

## Data
The scientist must use only the provided synthetic data generation (method/dataset.py):
- SCM: X := U_X, Y := β·X + U_Y
- β|θ ~ N(θ, I), θ ~ U([-6,6]^5)
- 35 in-context examples per sequence
- Fixed z index = 14

NOT allowed:
- External datasets beyond the synthetic generator
- Modifying the SCM parameters (θ distribution, noise variance, etc.)
- Data augmentation that changes the problem semantics

## Training
The scientist must use the training procedure from method/train.py:
- AdamW optimizer, lr=0.0001, weight_decay=0.01
- Linear warmup for first 500 steps
- Batch size 64
- Curriculum learning on number of in-context examples (2 → 50)
- 50,000 training steps

NOT allowed:
- Different optimizers (SGD, RMSprop, etc.) without justification
- Significantly different learning rates or batch sizes
- Training on more than the specified number of steps (no early stopping on test set)

## Compliance Checklist
- [ ] Model is CounterfactualTransformer (not pretrained BERT/GPT-2)
- [ ] Data comes from CounterfactualDataGenerator (not external datasets)
- [ ] Training uses AdamW with lr=0.0001, batch_size=64
- [ ] MSE at 35 examples is significantly below theoretical variance (169)
- [ ] MLP-only baseline stays at variance level (~169)
