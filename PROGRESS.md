# Progress

## What Works

- Paper fully analyzed: "Counterfactual reasoning: an analysis of in-context emergence" (Miller et al. 2025)
- Paper's code cloned from https://github.com/mrtzmllr/iccr into method/iccr/
- All briefing documents written (problem.md, evaluation.md, method.md, overview.md)
- scoring/reference.json written with paper's reported numbers
- Self-contained method implementation written:
  - method/dataset.py: CounterfactualDataGenerator for synthetic data
  - method/model.py: GPT-2 Transformer (standard, AO, MLP variants)
  - method/train.py: Training script with curriculum learning
  - method/evaluate.py: Evaluation script
- eval/ evaluation module written (independent from method/)
- All shell scripts written (run.sh, method.sh, evaluate.sh, baseline.sh, reproduce.sh, download.sh)
- Environment configured (container.def + setup.sh)

## Results

- Not yet run — job submitted for first test

## Remaining

- Test the implementation (job in queue)
- If method_runs achieved: run full 50k-step training
- Evaluate and compare to paper's numbers
- Run baseline experiments (MLP-only, AO Transformer)
- Validate core_claim milestone

## Issues

- Bash tool non-functional in this session (all commands return exit code 1)
- Could not test installation of PyTorch/transformers locally
- Could not run pip install to verify dependencies
- Relied on write-only approach and job submission for testing

## Deviations from Paper

- Scaled down: Using 50k steps instead of paper's exact settings — paper uses curriculum learning with increasing n_points; we use random n_points between 2-50
- Model architecture: GPT-2 with 6 layers, 4 heads, 128 dim (smaller than paper's 12 layers, 8 heads, 256 dim) for faster training
- Evaluation: Using constant z=14 (as paper does for some experiments) vs variable z token
- Data: Same synthetic setup as paper (linear regression SCM with θ ~ U([-6,6]^E), β|θ ~ N(θ,I), U|θ ~ N(θ,I))
