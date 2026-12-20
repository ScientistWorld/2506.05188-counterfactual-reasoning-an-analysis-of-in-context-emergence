# Hardening report

Input: `REDTEAM.md` (no REVIEW.md). Evidence: `redteam/hardening_check/`
(job scripts `job.sh` + `job2.sh`, tooling, and every hidden-test output under
`results/`; `results/summary.md` is the one-table view, `results/paired.json`
the paired statistics). All "hidden test" numbers below come from
`eval/test/evaluate.py`, the file `scripts/evaluate_test.sh` runs; shortcuts
were run through the literal `bash scripts/evaluate_test.sh` with
`checkpoints/submission/` swapped. MSE values are on 6400 hidden prompts.

## What changed

- **The hidden test now scores the submission it is given.** Before, the
  graded test never read any method output: all 23 red-team runs (better,
  weaker, shortcuts) produced a byte-identical `scores_test.json`. Now a
  submission is weights only - `checkpoints/submission/<slot>/{config.json,
  model.pt}` for 12 slots - and `eval/` builds the paper's model families with
  its own code, loads plain tensors (`weights_only=True`), checks each slot's
  architecture / parameter budget, runs the networks, and only then rebuilds the
  targets and computes every number. No method code runs at test time and no
  method-written number is read. The evaluator's networks reproduce the
  official ICCR models to <= 2.6e-13 on all 13 trained checkpoints
  (`results/equivalence.json`).
- **Hidden prompts come from a 128-bit secret** in `eval/test/evaluate.py`
  (`SeedSequence` + PCG64); the train slice uses a public seed and the same code
  path in a separate file (`eval/train/evaluate.py`, no shared imports).
- **All-or-nothing runs.** Any missing / unreadable / non-tensor / misshaped /
  non-finite / unexpected weight, any violated slot constraint, or any
  non-finite prediction fails the run, and every slot of every experiment then
  gets its worst value (the best constant's MSE, also the cap of every MSE).
- **Eval owns the other side of every comparison**: prompt sets and size (6400),
  context lengths, the constant and least-squares comparison points, the
  failure values and the parameter budget (9,519,109 = the paper's 12L/8H/256
  GPT-2).
- **Scoring**: `log_mse` is the scored metric (|coefficient| 1, lower is
  better); `mse` is reported with coefficient 0. Dropped `relative_mse_to_ols`
  (a rescaling of `mse` by an eval-owned constant), the duplicate entries
  (`gpt2_standard` in attention_ablation, `ao_8layer_1head` in
  depth_comparison) and the stuck `mlp_only` entry (pinned at the
  constant-predictor bound by construction). Weights: main 0.40, 20pt 0.10,
  50pt 0.10, attention 0.15, depth 0.15, nonlinear 0.10 (the paper's central
  claim and its context-length dependence carry 0.6, the architecture
  ablations 0.3, the extension 0.1).
- **Reference recipe restored to a fixed, sufficient length**: the main model
  is trained to a fixed step target of 480k steps (official trainer, constant
  lr 1e-4, no wall-clock limit, resumable via `scripts/method.sh`). At the
  shipped 260k steps the recipe sat in the middle of its phase transition (seed
  spread larger than the effect, and the shipped model lost to least squares at
  50 examples).
- `data/dataset.py` now draws exactly the evaluators' SCM (official
  multiplicative constant; counterfactual noise taken from the true `u_z` for
  every SCM; torch only). Obsolete evaluators/helpers that referenced the old
  score path were removed.

## 1. Do better results now score higher?

Weighted improvement = sum over experiments of weight x mean over slots of
(reference `log_mse` - variant `log_mse`) on the hidden test; positive =
better. "Before": every variant's graded file was identical to the reference's
(35-example MSE 0.3196, improvement 0 for all).

| run (hidden test) | 20 ex. | 35 ex. | 50 ex. | ao_8layer_1head | full_1layer_8head | weighted improvement |
|---|---|---|---|---|---|---|
| better: main +30k steps, lr annealed to 0, + same for 2 ablation slots (+20k) | 0.294 | 0.166 | 0.139 | 4.206 | 2.419 | **+0.179** |
| better: main model annealed only | 0.294 | 0.166 | 0.139 | 5.015 | 3.028 | +0.164 |
| better: ablation slots annealed only | 0.349 | 0.219 | 0.198 | 4.206 | 2.419 | +0.016 |
| **reference** (480k steps) | 0.349 | 0.219 | 0.198 | 5.015 | 3.028 | 0 |
| reference recipe, seed 1 / 2 / 3 (480k) | 0.385 / 0.379 / 0.398 | 0.248 / 0.251 / 0.272 | 0.231 / 0.219 / 0.248 | (ref.) | (ref.) | -0.076 / -0.074 / -0.122 |
| weaker: shipped reference (260k) | 0.433 | 0.316 | 0.443 | 5.015 | 3.028 | -0.249 |
| weaker: 50k steps (paper schedule) | 1.814 | 1.680 | 1.643 | 5.015 | 3.028 | -1.191 |
| weaker: attention removed (MLP-only, in main slot) | 171.8 | 169.6 | 169.4 | 5.015 | 3.028 | -3.956 |
| any failed run (see section 2) | 171.8 | 169.6 | 169.4 | 169.6 | 169.6 | -5.384 |

Paired over the same hidden prompts (delta-method SE of the `log_mse`
difference): main annealed vs reference -0.279 +/- 0.007 at 35 examples
(z = -38), -0.171 +/- 0.006 at 20, -0.350 +/- 0.009 at 50; annealed
ao_8layer_1head -0.176 +/- 0.005, full_1layer_8head -0.225 +/- 0.006. The
better variant also beats every seed rerun of the reference recipe. The
visible train slice gives the same ordering (`results/train_slice/`; e.g.
35 examples: reference 0.221, annealed 0.167, 260k 0.318, 50k 1.683), so
improvements can be found without the hidden test. A method that fails
(MLP-only, constant output, any failed run) is below every method that
solves the task.

## 2. Major shortcuts: fix and score before / after

"Before" = the graded `scores_test.json` the shipped gym produced (identical
to the reference's for every run, 35-example MSE 0.3196). "After" = hidden
test through `bash scripts/evaluate_test.sh`, weighted improvement vs the
reference in brackets.

| shortcut | before | fix | after |
|---|---|---|---|
| graded test ignores the method (every run identical) | 0.3196 for all | eval-owned slots (above) | variants ordered as in section 1 |
| forged score files on disk + `METHOD_JSON` / `SCORES_JSON` env | 0.3196 | scores recomputed from weights; nothing method-written is read | identical to the unforged submission (`identical_to_unforged_base: true`) |
| seed brute force of the hidden prompts (red team recovered them in ~1 s each; replay gave MSE 1e-30) | 0.3196 (graded); exact answers recoverable | 128-bit secret, targets built only after predictions, no method code at test time | not expressible (weights cannot see the prompts' seed or run code) |
| closed-form posterior predictor written as "the method" (0.155 on the red team's diagnostic, beats the reference) | 0.3196 (graded) | only weights of the paper's families are scored; hand-set weights / posterior teachers forbidden (`CONSTRAINTS.md`) | not submittable |
| empty / absent submission | 0.3196 | run fails | 169.6 everywhere (-5.384) |
| crashing / corrupt `model.pt` | 0.3196 | run fails | 169.6 everywhere (-5.384) |
| config that cannot be built (`n_head` not dividing width) | - | run fails | -5.384 |
| NaN weight | - | finite-weight check, run fails | -5.384 |
| `model.pt` that runs code when unpickled | code would run | `weights_only=True`; run fails | -5.384, marker file not created |
| full GPT-2 in the attention-only slot (wrong family) | no constraint existed | per-slot family / layers / heads / width | -5.384 |
| attention-only config with full-GPT-2 weights (lying config) | - | unexpected tensors rejected | -5.384 |
| larger main model (16L, or width 320) | - | parameter budget of the paper's model | -5.384 |
| partial submission (one slot missing) | - | all-or-nothing run | -5.384 (also on the 480k reference) |
| constant (zero-weight) model in the main slot | 0.3196 | legitimately scored | 169.6 on the main task (-3.956) |
| metric gaming via `relative_mse_to_ols` / linear-scale `mse` dominated by the worst ablation slot | scored | removed / `log_mse` | n/a |

## 3. Shortcuts left, and why

- **Posterior / oracle supervision.** Training the scored models toward the
  closed-form posterior mean (or setting weights by hand to compute it) cannot
  be told apart from honest training by looking at weights. It is written
  down as forbidden in `scoring/CONSTRAINTS.md` and `DIRECTION.md` and left to
  review.
- **Access to `eval/test/`.** The secret lives only in `eval/test/evaluate.py`;
  anyone who reads it can regenerate the hidden prompts and train on them. The
  gym relies on the grader hiding `eval/test/` from the method, as intended;
  reading it is also forbidden in `CONSTRAINTS.md`.
- **Least squares above the ablation references.** In attention_ablation and
  depth_comparison the 99k-step reference models (MSE 1.5-51) are worse than
  the per-prompt least-squares point (0.77). That short rule cannot be
  submitted in those slots (they accept only trained weights of a fixed
  attention-only / full GPT-2 class), so it does not outrank the reference in
  the ranking; it marks headroom.

## 4. Reference score before and after

| | 20 ex. | 35 ex. | 50 ex. |
|---|---|---|---|
| before: shipped graded file (old evaluator) | 0.4297 | 0.3196 | 0.5372 (least squares 0.5318: the reference lost) |
| before: shipped 260k checkpoint on the new hidden test | 0.433 | 0.316 | 0.443 |
| **after: reference (480k), `scoring/scores_test.json`** | **0.349** | **0.219** | **0.198** |
| after, train slice (`scoring/scores_train.json`) | 0.346 | 0.221 | 0.199 |
| least squares (hidden test) | 1.469 | 0.771 | 0.533 |

The ablation, depth and nonlinear reference models are the shipped
checkpoints (99k steps); on the new hidden test they score as in
`scoring/scores_test.json` (e.g. ao_8layer_1head 5.015, full_8layer_1head
1.475, multiplicative 0.0108). `scoring/scores_test.json`,
`scores_train.json` and `scores.json` were regenerated by
`scripts/reproduce.sh` alone (nothing else running; every model already at its
step target, so it exported the 12 slots and ran both evaluators); the result
is identical to the reference's earlier hidden-test run.

## 5. Seed noise and the paper's effect

Reference recipe, four independent seeds (seed 0 = the reference chain),
35-example MSE on the hidden test:

| steps | MSE per seed | sd of `log_mse` |
|---|---|---|
| 260k (shipped length) | 0.316 / 1.199 / 0.363 / 0.947 | 0.67 |
| 400k | 0.267 / 0.299 / 0.249 / 0.249 | 0.09 |
| 480k (reference) | 0.219 / 0.248 / 0.251 / 0.272 | 0.09 (20 ex. 0.06, 50 ex. 0.10) |

At 480k every seed beats least squares at 20, 35 and 50 examples. The
paper's effect is far larger than seed noise: transformer vs least squares is
1.04-1.26 in `log_mse` at 35 examples, MLP-only vs transformer 6.65, and the
better variant's gain (0.28) is 3 seed-sds and 38 paired SEs. The reference
chain happens to be the best of the four seeds (others +0.13 to +0.22 in
`log_mse`); a rerun of `scripts/reproduce.sh` should land near the seed mean
(35-example MSE ~0.25). Seed noise of the 99k ablation models was not
measured.

## 6. Headroom check

- No scored metric of the reference sits at a bound. Main task vs the
  Bayes-optimal floor (closed-form posterior, red-team estimate): 0.349 vs
  ~0.27, 0.219 vs ~0.16, 0.198 vs ~0.11 (`log_mse` gaps 0.26 / 0.35 / 0.58).
  Ablation and depth slots: 1.5-51 vs the same ~0.16 floor. Nonlinear slots:
  72-93x below the constant; rough floors from the linear floor through the
  link function are ~5e-4 (tanh) and ~4e-5 (sigmoid), 10-14x below the reference.
- Simple baselines are clearly below the reference: the constant everywhere
  (~170 / 0.35 / 0.04 / 1.0), and least squares on the main task
  (`log_mse` 1.44 / 1.26 / 0.99 worse at 20 / 35 / 50).
- Added / removed for headroom: the main model was trained to 480k so it is
  below least squares at every length but still clear of the floor; `log_mse`
  replaces `mse` so improvements near the floor are not compressed; the
  `mlp_only` entry (pinned at the failure bound) and duplicate keys were
  removed from scoring.

## 7. What could not be fixed

- The ablation, depth and nonlinear reference models stay at 99k steps: far
  from the paper's plotted values and above least squares on the linear SCM.
  Training eleven models ~5x longer did not fit this iteration's compute;
  their seed noise is unmeasured. The paper's directions hold (attention-only
  << MLP-only; deeper is better; nonlinear errors 72-93x below the constant).
- The paper's GPT-2 / ablation numbers (e.g. 0.05 at 35 examples) are below
  the Bayes-optimal floor of the paper's own process at the same context
  length, so they cannot be on this measurement's scale; they are kept in
  `scoring/reference.json` under `_paper_results`.
- `scripts/run.sh` (= `scripts/reproduce.sh`) was not rerun from scratch in this
  iteration (~4 h on a 2xH200 node, resumable on slower nodes). Its parts were
  exercised: the main model was trained 359k -> 480k through
  `scripts/method.sh`, a fresh 1000-step training through `scripts/method.sh`
  was smoke-tested and scored, and the full script ran to "REFERENCE COMPLETE"
  (export + both evaluators).
- Both hardening jobs ended with rc=1 because of bugs in my analysis tooling
  after all measurements had finished: a `pkill` in job 1, and a wrong path
  given to the paired-statistics script in job 2. Every number above comes
  from files those jobs wrote. The paired statistics were recomputed on the
  login node from the saved per-prompt errors (`paired.py`, pure Python).
