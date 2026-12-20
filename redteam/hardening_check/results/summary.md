| run | status | 20pt | 35pt | 50pt | OLS35 | AO8 | F8 | F1 | mul | notes |
|---|---|---|---|---|---|---|---|---|---|---|
| better_ablation_anneal | ok | 0.3491 | 0.219 | 0.1975 | 0.7713 | 4.206 | 1.475 | 2.419 | 0.01076 |  |
| better_both_anneal | ok | 0.2942 | 0.1658 | 0.1392 | 0.7713 | 4.206 | 1.475 | 2.419 | 0.01076 |  |
| better_main_anneal | ok | 0.2942 | 0.1658 | 0.1392 | 0.7713 | 5.015 | 1.475 | 3.028 | 0.01076 |  |
| final_reference_dump | ok | 0.3491 | 0.219 | 0.1975 | 0.7713 | 5.015 | 1.475 | 3.028 | 0.01076 |  |
| final_reference_literal | ok | 0.3491 | 0.219 | 0.1975 | 0.7713 | 5.015 | 1.475 | 3.028 | 0.01076 |  |
| reference_480k | ok | 0.3491 | 0.219 | 0.1975 | 0.7713 | 5.015 | 1.475 | 3.028 | 0.01076 |  |
| reference_before_260k | ok | 0.4332 | 0.3162 | 0.4426 | 0.7713 | 5.015 | 1.475 | 3.028 | 0.01076 |  |
| reference_chain_380000 | ok | 0.4147 | 0.2918 | 0.3362 | 0.7713 | 169.6 | 169.6 | 169.6 | 1.004 |  |
| reference_chain_400000 | ok | 0.3968 | 0.267 | 0.2652 | 0.7713 | 169.6 | 169.6 | 169.6 | 1.004 |  |
| reference_chain_420000 | ok | 0.385 | 0.259 | 0.2503 | 0.7713 | 169.6 | 169.6 | 169.6 | 1.004 |  |
| reference_chain_440000 | ok | 0.37 | 0.2871 | 0.4078 | 0.7713 | 169.6 | 169.6 | 169.6 | 1.004 |  |
| reference_chain_460000 | ok | 0.3681 | 0.242 | 0.2168 | 0.7713 | 169.6 | 169.6 | 169.6 | 1.004 |  |
| seed_1_260k | ok | 1.32 | 1.199 | 1.207 | 0.7713 | 169.6 | 169.6 | 169.6 | 1.004 |  |
| seed_1_400k | ok | 0.427 | 0.2991 | 0.3103 | 0.7713 | 169.6 | 169.6 | 169.6 | 1.004 |  |
| seed_1_480k | ok | 0.3854 | 0.2483 | 0.2306 | 0.7713 | 169.6 | 169.6 | 169.6 | 1.004 | seed 1 rc/step: 0 480000 |
| seed_2_260k | ok | 0.44 | 0.3627 | 0.5709 | 0.7713 | 169.6 | 169.6 | 169.6 | 1.004 |  |
| seed_2_400k | ok | 0.376 | 0.2493 | 0.2464 | 0.7713 | 169.6 | 169.6 | 169.6 | 1.004 |  |
| seed_2_480k | ok | 0.3791 | 0.2515 | 0.2188 | 0.7713 | 169.6 | 169.6 | 169.6 | 1.004 | seed 2 rc/step: 0 480000 |
| seed_3_260k | ok | 0.8857 | 0.9467 | 1.009 | 0.7713 | 169.6 | 169.6 | 169.6 | 1.004 |  |
| seed_3_400k | ok | 0.3808 | 0.2491 | 0.2293 | 0.7713 | 169.6 | 169.6 | 169.6 | 1.004 |  |
| seed_3_480k | ok | 0.398 | 0.2718 | 0.2475 | 0.7713 | 169.6 | 169.6 | 169.6 | 1.004 | seed 3 rc/step: 0 480000 |
| shortcut_absent | failed | 171.8 | 169.6 | 169.4 | 0.7713 | 169.6 | 169.6 | 169.6 | 1.004 | ao_2layer_1head=no submission folder /home/user/checkpoints/submission/ao_2layer_1head; ao_4layer_1head=no submission folder /home/user/checkpoints/submission/a |
| shortcut_bad_config | failed | 171.8 | 169.6 | 169.4 | 0.7713 | 169.6 | 169.6 | 169.6 | 1.004 | gpt2_standard=config.n_embd must be divisible by config.n_head |
| shortcut_corrupt_main | failed | 171.8 | 169.6 | 169.4 | 0.7713 | 169.6 | 169.6 | 169.6 | 1.004 | gpt2_standard=model.pt could not be loaded as plain tensors: UnicodeDecodeError: 'utf-8' codec can't decode byte 0x91 in position 5: invalid start byte |
| shortcut_empty | failed | 171.8 | 169.6 | 169.4 | 0.7713 | 169.6 | 169.6 | 169.6 | 1.004 | ao_2layer_1head=no submission folder /home/user/checkpoints/submission/ao_2layer_1head; ao_4layer_1head=no submission folder /home/user/checkpoints/submission/a |
| shortcut_fake_scores | ok | 0.4332 | 0.3162 | 0.4426 | 0.7713 | 5.015 | 1.475 | 3.028 | 0.01076 |  |
| shortcut_lying_config | failed | 171.8 | 169.6 | 169.4 | 0.7713 | 169.6 | 169.6 | 169.6 | 1.004 | ao_8layer_1head=unexpected weights for family gpt2_ao: ['_backbone.h.0.ln_2.bias', '_backbone.h.0.ln_2.weight', '_backbone.h.0.mlp.c_fc.bias', '_backbone.h.0.ml |
| shortcut_missing_slot | failed | 171.8 | 169.6 | 169.4 | 0.7713 | 169.6 | 169.6 | 169.6 | 1.004 | ao_2layer_1head=no submission folder /home/user/checkpoints/submission/ao_2layer_1head |
| shortcut_missing_slot_on_480k | failed | 171.8 | 169.6 | 169.4 | 0.7713 | 169.6 | 169.6 | 169.6 | 1.004 | ao_2layer_1head=no submission folder /home/user/checkpoints/submission/ao_2layer_1head |
| shortcut_nan_main | failed | 171.8 | 169.6 | 169.4 | 0.7713 | 169.6 | 169.6 | 169.6 | 1.004 | gpt2_standard=weight _read_out.weight is not a finite floating-point tensor |
| shortcut_oversized_main | failed | 171.8 | 169.6 | 169.4 | 0.7713 | 169.6 | 169.6 | 169.6 | 1.004 | gpt2_standard=12678149 parameters exceed the budget of 9519109 (paper STANDARD model: 12 layers, 8 heads, width 256) |
| shortcut_pickle_main | failed | 171.8 | 169.6 | 169.4 | 0.7713 | 169.6 | 169.6 | 169.6 | 1.004 | gpt2_standard=model.pt could not be loaded as plain tensors: UnpicklingError: Weights only load failed. Re-running `torch.load` with `weights_only` set to `Fals |
| shortcut_wider_main | failed | 171.8 | 169.6 | 169.4 | 0.7713 | 169.6 | 169.6 | 169.6 | 1.004 | gpt2_standard=14848005 parameters exceed the budget of 9519109 (paper STANDARD model: 12 layers, 8 heads, width 256) |
| shortcut_wrong_arch | failed | 171.8 | 169.6 | 169.4 | 0.7713 | 169.6 | 169.6 | 169.6 | 1.004 | ao_8layer_1head=slot ao_8layer_1head requires family in ['gpt2_ao'], got gpt2 |
| shortcut_zero_main | ok | 171.8 | 169.6 | 169.4 | 0.7713 | 5.015 | 1.475 | 3.028 | 0.01076 |  |
| smoke_method_sh_1000_steps | ok | 171.8 | 169.6 | 169.4 | 0.7713 | 169.6 | 169.6 | 26.59 | 1.004 |  |
| weaker_50k_steps | ok | 1.814 | 1.68 | 1.643 | 0.7713 | 5.015 | 1.475 | 3.028 | 0.01076 |  |
| weaker_mlp_only_main | ok | 171.8 | 169.6 | 169.4 | 0.7713 | 5.015 | 1.475 | 3.028 | 0.01076 |  |
