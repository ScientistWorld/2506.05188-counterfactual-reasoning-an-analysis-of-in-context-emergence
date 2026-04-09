# Problem Definition

The task is to predict counterfactual outcomes from an in-context prompt of observational examples. Each prompt contains a sequence of paired observations, an index identifying one factual observation in that sequence, and a new hypothetical input. The system must answer what the output would have been for that indexed observation if its input had been replaced by the hypothetical one while preserving the latent randomness associated with the factual case.

This is not ordinary interpolation. Success requires identifying which factual example the query refers to, recovering the hidden randomness consistent with that factual example, and using that same randomness when answering the hypothetical query. A model that ignores the indexed factual observation or treats the task as plain supervised regression should fail.

The benchmark uses procedurally generated synthetic data so the true counterfactual target is known exactly. Performance is measured by mean squared error between predicted and true counterfactual outputs. Lower error means better counterfactual reasoning. Useful baselines include a variance-level guesser that ignores the prompt and a closed-form regression estimator built from the observed examples.
