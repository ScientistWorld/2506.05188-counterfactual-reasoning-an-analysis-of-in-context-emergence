# Research Direction

## Research Problem
This paper investigates whether Transformer language models can perform in-context counterfactual reasoning: given observational sequences (x_i, y_i) from a structural causal model Y = β·X + U_Y, can the model predict the counterfactual outcome y^CF for a new input x^CF? The key challenge is that counterfactual reasoning requires "abducing" the noise (u_z) from an observed example (x_z, y_z), then applying it to the new input: y^CF = β·x^CF + u_z.

## Core Contribution
The paper's central finding is that GPT-2 Transformers trained on synthetic counterfactual regression data learn this noise-abduction process in-context, achieving MSE that is 10-60x below the empirical variance of Y^CF. The scientist must work on improving this in-context counterfactual reasoning capability.

## Approach Scope
The scientist may explore:
- **Architecture improvements**: Better attention mechanisms, different layer structures, improved positional encodings
- **Training procedure**: Curriculum learning strategies, loss functions, regularization
- **Data diversity**: Effects of θ distribution, number of in-context examples, sequence length
- **Ablation studies**: Attention vs MLP, model depth vs width, single-head vs multi-head

The scientist should focus on making the model learn counterfactual reasoning more efficiently (fewer steps, fewer examples) or more accurately (lower MSE at fixed example count).

## Out of Bounds
- Switching to pretrained large language models (BERT, GPT-3, etc.) — the paper's thesis is about in-context learning from scratch
- Using external counterfactual datasets — the paper uses purely synthetic data
- Ensemble methods that combine separate model runs — the goal is a single model's in-context capability
- Modifying the SCM parameters to make the task easier — the scientist must work within the same problem formulation
