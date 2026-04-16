# Progress

## Status

Current state: `method_runs`

## What Works

- The workspace contains the paper-specific benchmark scaffold for linear counterfactual regression, with method-agnostic problem, data, baseline, and evaluation code.
- The official ICCR code release is vendored under [method/iccr](/home/user/method/iccr), and active training/evaluation runs through [method/launch_iccr.py](/home/user/method/launch_iccr.py) so the released source tree takes precedence over local scaffolding.
- [scripts/evaluate.sh](/home/user/scripts/evaluate.sh) is method-agnostic: it computes variance and OLS baselines in `eval/`, then optionally merges a method-emitted JSON file.
- [environment/container.def](/home/user/environment/container.def) and [environment/setup.sh](/home/user/environment/setup.sh) keep the required split: OS-level setup in the container definition, Python packages in setup.
- Job `7a0ad852-f8e` completed the official GPT-2 counterfactual-regression training/evaluation path and wrote a proposed-method score entry for `counterfactual_regression_main -> gpt2_standard`.
- Job `e5c77660-4ca` continued the same official checkpoint toward 200k target steps until Hive reassigned the node. The training trace was healthy and the checkpoint file timestamp advanced, but the job was killed before evaluation.

## Results Achieved

Primary reproduced experiment at 35 in-context examples:

| Method | MSE | log MSE | Status |
| --- | ---: | ---: | --- |
| `variance_baseline` | 166.7156 | 5.1163 | Recomputed baseline |
| `ols_optimal` | 0.7720 | -0.2587 | Recomputed baseline |
| `gpt2_standard` | 1.3613 | 0.3084 | Official ICCR 100k-target run |

The learned GPT-2 model is about 122x lower MSE than the variance baseline, so the method is learning nontrivial counterfactual structure. It is still worse than the reproduced OLS baseline and much worse than the paper's visually extracted GPT-2 reference (`mse~0.05`), so I am not claiming `core_claim` yet.

The latest checkpoint detail file reports `train_step=98000` even though the completed job targeted 100k steps. This appears to be the released trainer's save cadence/semantics; the next job resumes the same checkpoint and extends the target to 200k steps.

Job `1cd2dcb2-119` failed before additional training because the 100k continuation still used the 50k-step diversity value. The released sampler requires `diversity == train_steps * batch_size * n_dims`, so the run scripts now derive diversity dynamically.

Job `8017c8a2-e27` completed the 100k continuation successfully and improved the official-method MSE from 1.7321 to 1.3613, but it still did not beat OLS.

Job `e5c77660-4ca` was killed by Hive node reassignment after about 45 minutes (`exit=-9`). The latest stderr reached about 81.4k of 102k continuation steps with non-diverging losses, and Hive recorded two checkpoint snapshots. Since no evaluation ran, the canonical scores still reflect the 100k-target result above.

## Issues Encountered

- Earlier inherited local code leaked the target token and produced invalid learned scores; those stale results were removed.
- Several runtime blockers had to be fixed before the official release could run: container/setup split regressions, broken overlay `transformers`, missing vendored dummy stubs, `dataset.py` import shadowing, and a Quinine CLI failure on standalone negative values.
- The first 100k continuation attempt exposed one more official-code invariant: large task-diversity settings must scale with the active training horizon.
- The current official learned score is still not strong enough to support the central quantitative claim against OLS.
- The 200k continuation was interrupted by cluster node reassignment before evaluation. This is an infrastructure interruption, not evidence that the paper method failed.

## What Remains

- Run an evaluation-only recovery job on the latest saved official checkpoint from the interrupted 200k continuation and compare it against OLS.
- If the recovered checkpoint still does not beat OLS, continue training in shorter resumable increments with enough wall-clock margin for evaluation.
- Claim `core_claim` only if the same paper algorithm clearly supports the central counterfactual-reasoning claim, preferably by beating or matching the OLS comparator on the primary setting.
- After the core claim is supported, expand to additional axes from the paper, such as more context lengths or architecture ablations.

## Deviations From Paper

- The active method is the released ICCR algorithm and configuration for the main linear-regression task.
- The next job extends the training horizon to 200k target steps to diagnose whether the current checkpoint is still undertrained. This is longer than the paper's main reported setting, so the primary reference number in `scoring/reference.json` remains the paper's reported main result and the deviation is documented here.
