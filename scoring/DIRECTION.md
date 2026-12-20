# Research Direction

In-context counterfactual prediction on synthetic structural causal models: a
sequence model reads factual observations of a prompt-specific mechanism, an
index token and a hypothetical input, and predicts the counterfactual outcome
with the indexed observation's noise held fixed.

In scope: better sequence models within the main slot's parameter budget,
better training procedures (optimisation, schedules, curricula, data
quantity/diversity drawn from the task's generator, regularisation, model
selection on the train slice), and better training of the fixed model classes
of the ablation, depth and nonlinear slots.

Out of scope: changing the task, the evaluators or the prompt format; using
the hidden test; external data or pretrained models; and writing the known
generating process into the predictor (closed-form posterior or oracle
predictions as targets or teachers, hand-set weights) - see
`scoring/CONSTRAINTS.md`.
