# Overview: In-Context Counterfactual Reasoning

## Paper
"Counterfactual reasoning: an analysis of in-context emergence"  
Miller, Schölkopf, Guo (Max Planck Institute / ETH Zurich / Cambridge)  
NeurIPS 2025

## Core Claim
Language models (Transformers) can perform in-context counterfactual reasoning: given a sequence of observations from a latent parameter θ, they can predict the outcome of a hypothetical (counterfactual) scenario — inferring noise and applying it to new inputs.

## Method
Train decoder-only Transformer (GPT-2 architecture) on synthetic sequences where:
- X := U_X (noise), Y := β·X + U_Y (linear regression with noise)
- β|θ ~ N(θ, I), U_X|θ ~ N(θ, I), U_Y|θ ~ N(θ, I)
- Model predicts y^CF given (x_1,y_1,...,x_n,y_n,z,x^CF)

## Key Results
1. Transformers achieve low MSE (~0.5-1.0) vs theoretical variance ~169
2. Self-attention is critical; MLP-only fails
3. Deeper models perform better
4. Data diversity in pre-training improves OOD generalization
5. Noise abduction head emerges at layer 7

## This Reproduction
Focus on the core linear regression task (Section 4.1) with GPT-2 STANDARD architecture.
