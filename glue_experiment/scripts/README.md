## Description
Here you can see scripts which run tuners with different parameters.

Default run scenario for SimplexLoRA:
```
./run_simplex_lora_glue.sh
```

Run scenario for any other adapter:
```
./run_adapter_name_glue.sh
```

The name of the script matches the name of the tuner it uses.

Remove loops for simple experiments.

## SimplexLoRA arguments

* `--lora_r` — default LoRA rank.
* `--simplex_t` — number of steps between rank updates (T in the paper).
* `--simplex_k` — number of rank updates (K in the paper).
* `--learning_rate` — learning rate for adapter matrices A, B.
* `--learning_rate_w` — learning rate for simplex importance weights ω (paper uses 5).
* `--ft_strategy SimplexLoRA` — activate the simplex-projected adaptive-rank algorithm.
* `--lora_extension smart` — rank-update strategy (only "smart" is supported).

Other PEFT parameters are documented in `src/config.py`.
