# Evaluation

How success is measured. Describe only the metrics, targets, and evaluation procedure — do NOT describe the paper's method or how they achieved these results.

## Metrics

### Primary Metric: In-context MSE (Mean Squared Error)
The mean squared error between predicted counterfactual values and ground truth counterfactual values, averaged over all test sequences.

For a batch of B sequences, each with embedding dimension E:
```
MSE = (1/(B·E)) * Σ_b || ŷ_{b,z_b}^CF - y_{b,z_b}^CF ||²
```

Where `z_b` is the index token identifying which factual observation the counterfactual query is based on.

Lower MSE = better counterfactual reasoning.

### Supporting Metrics
- **Log-transformed MSE**: `log(MSE)` — used in the paper's plots for better visual scaling
- **Comparison to theoretical variance**: `MSE / Var(Y^CF)` — ratio showing how much better than random guessing
- **Comparison to OLS baseline**: MSE relative to ordinary least squares estimator — shows whether the model beats a simple statistical baseline

### What is "good" performance?
- Random guessing (predicting 0) gives MSE = Var(Y^CF) ≈ 169 (for the standard linear setup)
- An OLS estimator using all in-context examples gives MSE between ~0.47 and ~0.61 (for 50 and 30 examples respectively)
- A good counterfactual reasoner should achieve MSE significantly below variance and competitive with OLS

## Baselines and Targets

### Baselines
1. **Variance baseline** (random guessing): predicting 0 gives MSE = Var(Y^CF) ≈ 169 (log MSE ≈ 5.13)
2. **OLS estimator**: computes regression coefficients from in-context examples, then applies to counterfactual input. MSE ≈ 0.47–0.61 depending on number of in-context examples.
3. **MLP-only Transformer**: Transformer with attention disabled — cannot copy values from context. Should perform at variance level (no counterfactual reasoning).
4. **RNN baselines** (LSTM, GRU, Elman RNN): recurrent architectures for comparison.

### Target Performance Levels
- **MLP-only**: MSE ≈ Var(Y^CF) ≈ 169 (no learning, constant at variance level)
- **GPT-2 / Standard Transformer**: MSE significantly below variance, approaching OLS performance
- **With sufficient in-context examples (35+)**: MSE approaches or beats OLS baseline

## Evaluation Protocol

### Data Generation
- Synthetic dataset: linear regression with additive noise
- Each sequence: `(x₁, y₁), ..., (xₙ, yₙ), z, x^CF, y^CF` where `yᵢ = β·xᵢ + uᵢ`
- Latent parameter `θ` drawn from uniform distribution over [-6, 6]^E
- Regression coefficient `β ~ N(θ, I_E)` and noise `U_X, U_Y ~ N(θ, I_E)`
- Number of in-context examples `n` varies from 2 to 50
- Evaluation on unseen test set (new θ values not seen during training)

### Evaluation Procedure
1. Generate a test set of 6400 sequences (or as many as computationally feasible)
2. For each sequence, compute the model's prediction at the counterfactual position
3. Compute MSE between predictions and ground truth
4. Report mean and standard deviation (with bootstrapped error bars if possible)

### Evaluation Conditions
- **In-distribution**: test data from same distribution as training (same range of θ)
- **Out-of-distribution (OOD)**: test data from a different distribution (e.g., NORMAL vs UNIFORM sampling of θ)

### Key Evaluation Variables
- Number of in-context examples (2 to 50+)
- Model architecture (Transformer vs RNN variants)
- Attention mechanism (full Transformer vs attention-only vs MLP-only)
- Model depth and width
- Data diversity during pre-training (effective support size of θ distribution)
