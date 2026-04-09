# Paper's Method

The paper studies in-context counterfactual reasoning with decoder-only Transformers trained from scratch on synthetic sequences generated from a latent-variable structural causal model. For the main linear task, each sequence is built from observational pairs, an index token identifying the factual observation of interest, a counterfactual input, and the target counterfactual output.

The key computational requirement is noise abduction. Given a factual pair `(x_z, y_z)` and a hypothetical input `x^CF`, the method must infer the latent noise consistent with the factual pair and reuse that same noise when producing `y^CF`. In the linear setup this corresponds to learning the transformation `y^CF = beta * x^CF + (y_z - beta * x_z)` in context rather than by explicit symbolic programming.

The reproduced implementation keeps the paper’s approach family:

- synthetic latent-variable data generation with indexed factual examples,
- decoder-only Transformer variants for the proposed model and ablations,
- autoregressive training with MSE on the counterfactual target,
- the paper’s main architectural comparisons: full Transformer, attention-only, MLP-only, and depth/head reallocations,
- the paper’s nonlinear extensions for alternative causal mechanisms.

The workspace also vendors the paper authors’ released repository in [method/iccr](/home/user/method/iccr) for reference and reproduces the benchmark with a local implementation in [method](/home/user/method).
