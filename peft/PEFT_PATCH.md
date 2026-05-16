# PEFT Fork Patch Notes

This directory vendors HuggingFace PEFT v0.12.1.dev0 with a minimal patch to support
**SimplexLoRA**. Install via `pip install ./peft` from the repository root.

## Why a fork

SimplexLoRA introduces a per-adapter scalar importance weight `ω_i ≥ 0` constrained
to the scaled simplex `n · Δ_{n-1}`. The weights are optimized jointly with the
LoRA adapter matrices and projected onto the simplex at scheduled intervals
(see paper, Sec. 2). Implementing this requires:

1. A new `ParameterDict` on every `LoraLayer` that stores `ω` per adapter.
2. Multiplying the LoRA delta `A·B` by `ω` in the forward pass.
3. A new `PeftType` enum entry so the state-dict save/load logic knows which
   parameters belong to a SimplexLoRA adapter.
4. A `use_simplex_lora` flag on `LoraConfig` so the config layer can opt in.

None of these can be expressed through the public PEFT API alone, hence the fork.

## Files changed vs upstream PEFT v0.12.1.dev0

| File | Change |
|------|--------|
| `src/peft/tuners/lora/layer.py` | `LoraLayer.__init__` adds `self.use_simplex_lora: dict[str, bool] = {}` and `self.simplex_weight: ParameterDict = {}`. `update_layer` registers `ω` (init at 1.0) under `"simplex_weight"` and appends it to `adapter_layer_names`. Forward pass multiplies the LoRA contribution by `simplex_weight[adapter]`. |
| `src/peft/tuners/lora/config.py` | Adds `use_simplex_lora: bool = False` field. |
| `src/peft/tuners/lora/{aqlm,awq,bnb,eetq,hqq,model}.py` | Propagate `use_simplex_lora` through quantization wrappers and the LoRA model. |
| `src/peft/utils/peft_types.py` | Adds `PeftType.SIMPLEXLORA = "SIMPLEXLORA"`. |
| `src/peft/utils/save_and_load.py` | Adds a `PeftType.SIMPLEXLORA` branch. SimplexLoRA shares the LoRA parameter prefix `lora_` (uses standard `lora_A`/`lora_B` modules) and additionally captures the `simplex_weight` ParameterDict on each layer. |

Everything else is unmodified upstream code. No public API symbols were removed
or renamed; legacy code that depends only on stock PEFT continues to work.

## Reproducing the patch

```bash
# Diff against the upstream tag the fork was created from:
git remote add upstream https://github.com/huggingface/peft.git
git fetch upstream
git diff v0.12.1.dev0..HEAD -- peft/src/peft
```
