# Problem Definition

The task is to predict counterfactual outcomes from an in-context prompt of observational examples. Each prompt contains a sequence of paired observations, an index identifying one factual observation in that sequence, and a new hypothetical input. The system must answer what the output would have been for that indexed observation if its input had been replaced by the hypothetical one while preserving the latent randomness associated with the factual case.

This is not ordinary interpolation. Success requires using the indexed factual example and the hypothetical query together in a way that is consistent with the benchmark target. A model that ignores the index token, ignores the factual example it points to, or treats the task as ordinary pooled supervised regression should fail.

The benchmark uses procedurally generated synthetic data so the true counterfactual target is known exactly. Performance is measured by mean squared error between predicted and true counterfactual outputs. Lower error means better counterfactual reasoning. Useful baselines include a variance-level guesser that ignores the prompt and a closed-form regression estimator built from the observed examples.
