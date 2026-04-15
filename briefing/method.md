# Method: In-Context Counterfactual Reasoning via Transformer

## Paper's Approach

The paper trains decoder-only Transformer models (GPT-2 architecture) on synthetic counterfactual reasoning sequences.

## Model Architecture

**GPT-2 (STANDARD)**:
- 12 layers, 8 attention heads
- Hidden dimension D = 256
- Absolute positional embeddings
- No layer normalization (per paper, ignored for simplicity)

## Training Setup

- **Optimizer**: AdamW, lr = 1e-4
- **Batch size**: 64
- **Training steps**: 50,000-100,000
- **Loss**: MSE on counterfactual prediction
- **Data**: Synthetic linear regression with additive noise, embedding dimension E=5

## Key Observations from Paper

1. **Self-attention is critical**: MLP-only models fail (MSE stays at theoretical variance)
2. **Model depth matters**: Deeper models perform better with same number of attention heads
3. **Data diversity helps**: More diverse pre-training (larger effective support size) improves OOD generalization
4. **Emergent behavior**: After sufficient training, a "noise abduction head" emerges in designated attention heads
5. **Phase transitions**: Models exhibit sharp improvements after certain training thresholds

## Sequence Format

Input tokens are E-dimensional real vectors encoded as tokens. Each token is passed through embedding + positional layers.

Format: [x_1][y_1][x_2][y_2]...[x_n][y_n][z][x^CF] -> predict [y^CF]

The model is trained autoregressively to predict the counterfactual target token.
