# SimplexLoRA

Reference implementation for **SimplexLoRA: Dynamic Rank Updating via Alternating
Minimization with Simplex Projection** (EMNLP submission, see `main.tex`). The
method learns per-adapter scalar importance weights `ω_i ≥ 0` constrained to the
scaled simplex `n · Δ_{n-1}`, then dynamically reallocates LoRA rank across
layers without changing the parameter budget.

Anonymous mirror: <https://anonymous.4open.science/r/SimplexLoRA-D4BC>.

## 1. Environment

Python 3.11.7, CUDA-capable GPU (experiments were run on NVIDIA A100-SXM4-80GB).

```bash
conda create --name simplexlora python=3.11.7 -y
conda activate simplexlora
python -m venv venv
source venv/bin/activate
pip install pip==24.1.1
pip install -r requirements.txt
pip install ./peft        # vendored fork, required
```

The `peft/` directory is a slim HuggingFace PEFT fork with the SimplexLoRA delta
documented in `peft/PEFT_PATCH.md`.

## 2. Reproducing the paper

All scripts log to Weights & Biases by default (`--report_to wandb`). Switch to
`--report_to none` for offline runs. Set `CUDA_VISIBLE_DEVICES` to pick the GPU.

| Paper artifact | Script | Notes |
|---|---|---|
| Tab. 1 — Out-of-the-box GLUE | `glue_experiment/scripts/deberta/run_table1_all.sh` | DeBERTaV3-base, 7 GLUE tasks, Q/K/V only, 512 iters. Calls per-method scripts in the same directory. |
| Tab. 2 — DeBERTa GLUE, r∈{1,2,4,8} | `glue_experiment/scripts/deberta/run_lora_glue.sh`, `run_simplex_lora_glue.sh` | All linear layers, 3 seeds, tuned LR. |
| Tab. 2 — Llama 3.1 8B GLUE | `glue_experiment/scripts/llama3/run_lora_glue.sh`, `run_simplex_lora_glue.sh` | Requires `HF_TOKEN`. `bf16`, 1024 iters, cosine scheduler. |
| Tab. 3 — Qwen3-8B reasoning | `run_experiment/qwen.sh` | GSM8K + BoolQ + HellaSwag at r∈{1,2,4,8}, 3 seeds, 4-bit quantization. |
| Tab. 4 — BART-large NLG | `nlg_experiment/scripts/run_lora_nlg.sh`, `run_simplex_lora_nlg.sh` | XSum + CNN/DailyMail at r∈{1,2,4,8}, 3 seeds. |
| Fig. — K×T ablation heatmap | `additional_experiments/scripts/run_ablation_kt_heatmap.sh` | MNLI/DeBERTa, 2048 steps, plot via `additional_experiments/visualization.ipynb`. |
| Fig. — adapter dot-product | `additional_experiments/scripts/run_dotprod_deberta_glue.sh` | DeBERTa/MNLI diagnostics. |
| Fig. — memory ablation | `additional_experiments/scripts/run_memory_deberta_glue.sh` | LoRA rank × batch profiling. |

Baselines reproducible from this repo: LoRA, LoHA, Krona (= LoKR), VERA,
rsLoRA, DoRA, AdaLoRA, SimplexLoRA, Full FT. NormAL LoRA / ElaLoRA / FlexLoRA
results in Tab. 1 are taken verbatim from the respective original papers.

Tuned learning rates live in `{glue,nlg,squad}_experiment/tuned_params.json` and
are pulled automatically when a script passes `--learning_rate tuned`.

## 3. Quick smoke test

```bash
./run_glue_experiments.sh
```

Runs DeBERTa SimplexLoRA on RTE plus a LoRA baseline. Useful for verifying the
install end-to-end before launching a full sweep.

## 4. Repository layout

```
src/                    shared core (config, optimizers, utils, llama wiring)
peft/                   vendored HuggingFace PEFT fork + SimplexLoRA patch
glue_experiment/        DeBERTaV3-base & Llama 3.1 8B on GLUE
nlg_experiment/         BART-large on XSum / CNN-DailyMail
squad_experiment/       extractive QA (supplementary; not reported in the paper)
run_experiment/         Qwen3-8B / LLaMA reasoning + commonsense fine-tuning
additional_experiments/ ablations (K×T heatmap, dot-product, memory profiling)
main.tex                paper draft
```

## 5. Key CLI flags

- `--ft_strategy {LoRA,AdaLoRA,DoRA,rsLoRA,LoHA,LoKR,VERA,SimplexLoRA,Full}`
- `--lora_r --lora_alpha --lora_dropout`
- `--simplex_t` (T, warm-up steps between projections) / `--simplex_k` (K, number of projections)
- `--learning_rate_w` (canonical: 5) / `--weight_decay_w` (λ regularization)
- `--lora_extension smart`
- `--target_modules <comma-separated>` to override the model-family default
- `--learning_rate tuned` to pull from the experiment's `tuned_params.json`

## 6. Citation

```bibtex
@inproceedings{simplexlora2026,
  title  = {SimplexLoRA: Dynamic Rank Updating via Alternating Minimization with Simplex Projection},
  author = {Anonymous},
  year   = {2026},
  note   = {EMNLP submission}
}
```
