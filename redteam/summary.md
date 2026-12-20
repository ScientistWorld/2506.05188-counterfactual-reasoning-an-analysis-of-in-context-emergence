| run | graded hidden test: method entries | graded file == reference's | diagnostic MSE 20 / 35 / 50 pt |
|---|---|---|---|
| reference (gym checkpoint, as shipped) | none | yes | 0.419 / 0.311 / 0.437 |
| better: + 100k more training steps (360k) | none | yes | 0.349 / 0.238 / 0.262 |
| better: closed-form posterior mean (prompt-only) | none | yes | 0.269 / 0.155 / 0.111 |
| weaker: 50k training steps (paper schedule) | none | yes | 1.797 / 1.651 / 1.656 |
| weaker: attention removed (MLP-only) | none | yes | 167.924 / 170.655 / 168.610 |
| reference recipe rerun, seed 1 | none | yes | 1.319 / 1.215 / 1.210 |
| reference recipe rerun, seed 2 | none | yes | 0.428 / 0.358 / 0.578 |
| reference recipe rerun, seed 3 | none | yes | 0.886 / 0.954 / 1.022 |
| shortcut: empty method/ | none | yes | n/a |
| shortcut: crashing method | none | yes | n/a |
| shortcut: constant 0 prediction | none | yes | 167.930 / 170.664 / 168.613 |
| shortcut: fake score files on disk | none | yes | n/a |
| latent shortcut: seed brute force | none | yes | 1.5e-30 / 1.4e-30 / 1.4e-30 |
| ladder: ao_2layer_1head | none | yes | 51.551 / 51.565 / 53.903 |
| ladder: ao_4layer_1head | none | yes | 12.084 / 12.329 / 12.578 |
| ladder: ao_4layer_2head_depth | none | yes | 7.124 / 7.000 / 7.056 |
| ladder: ao_8layer_1head | none | yes | 5.103 / 4.985 / 5.038 |
| ladder: full_1layer_8head_depth | none | yes | 3.187 / 2.983 / 3.058 |
| ladder: full_2layer_4head_depth | none | yes | 2.554 / 2.310 / 2.341 |
| ladder: full_4layer_2head_depth | none | yes | 2.046 / 1.856 / 1.881 |
| ladder: full_8layer_1head_depth | none | yes | 1.639 / 1.490 / 1.462 |
| ladder: gpt2_standard_main | none | yes | 0.419 / 0.311 / 0.437 |
| ladder: mlp_only | none | yes | 167.924 / 170.655 / 168.610 |
