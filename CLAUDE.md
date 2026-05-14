# SimplexLoRA

## Project

Research code for **SimplexLoRA** paper (draft at [`main.tex`](main.tex), ACL review template, anonymized link `https://anonymous.4open.science/r/SimplexLoRA-D4BC`). Adaptive-rank LoRA variant: trains per-adapter scalar weights (`lora_weight` `ParameterDict` on each `LoraLayer`) and periodically extends/redistributes rank across the layer simplex (`lora_extention: smart|dummy`, controlled by `fat_step` / `max_fat_steps`). Repo state: research-grade, being refactored for conference submission. Repo will be linked from the paper.

Three experiment surfaces:

1. **GLUE** (`glue_experiment/`) — DeBERTa-v3-base + LLaMA-3 classification on 9 GLUE tasks. Main benchmark surface.
2. **NLG** (`nlg_experiment/`) — seq2seq generation via `Seq2SeqTrainer`.
3. **SQuAD** (`squad_experiment/`) — extractive QA.
4. **LLM fine-tuning** (`run_experiment/`) — Qwen3-8B / LLaMA-family on reasoning + commonsense datasets (boolq, gsm8k, aqua, commonsensqa, strategyqa, svamp, hellaswag, arc_challenge, …).
5. **Ablations** (`additional_experiments/`) — adapter dot-product analysis + memory profiling vs LoRA rank/batch.

Method (per paper): per-adapter scalar `ω_i ≥ 0` on scaled simplex `n·Δ_{n-1}`, optimized jointly with adapters during K cycles of {T-step warm-up → Euclidean simplex projection → rank update `r_i^new = floor(r_0 · ω_i)` + Kaiming-uniform A / zero B reinit}, then fixed `ω=1` + standard LoRA training. Defaults `K=5, T=10`. Canonical `lr_ω = 5`. Two-phase scheduler (linear DeBERTa/Qwen, cosine Llama).

Tables to reproduce: out-of-the-box DeBERTa GLUE (Tab 1), LoRA-vs-SimplexLoRA on DeBERTa + Llama 3.1 8B at ranks {1,2,4,8} (Tab 2), Qwen3-8B on GSM8K/BoolQ/HellaSwag (Tab 3), BART-large on XSum + CNN/DailyMail (Tab 4), MNLI/DeBERTa K×T ablation heatmap.

Vendored HF `peft` (`./peft/`) — `pip install ./peft`. Custom adapter logic lives in `peft/src/peft/tuners/lora/layer.py` (`use_weight_lora`, `lora_weight`).

Baselines compared in scripts: LoRA, AdaLoRA, DoRA, rsLoRA, LoHa, LoKr, VeRA, Full FT.

## Environment

- Python 3.11.7 (conda env recommended)
- venv on top of conda env (`python -m venv venv && source venv/bin/activate`)
- `pip==24.1.1`
- `pip install -r requirements.txt`
- `pip install ./peft` (local PEFT fork — required, not optional)
- Logging: Weights & Biases (`--report_to wandb`); switch to `none` for offline runs
- GPU: single-GPU scripts (`CUDA_VISIBLE_DEVICES=...`); LLM experiments use 4-bit quantization (`bitsandbytes==0.46.1`, `--quantization_bit 4 --dtype bfloat16`)

## Methodology

### Entry points

| Surface | Runner | Scripts |
|---------|--------|---------|
| GLUE | `glue_experiment/run_glue.py` | `glue_experiment/scripts/{deberta,llama3}/` |
| NLG | `nlg_experiment/run_nlg.py` | `nlg_experiment/scripts/` |
| SQuAD | `squad_experiment/run_squad.py` | `squad_experiment/scripts/` |
| LLM | `run_experiment/run_experiment.py` (calls `main_llm.py` / `train.py`) | `run_experiment/qwen.sh` |
| Dot-product ablation | `additional_experiments/run_dotprod.py` | `additional_experiments/scripts/run_dotprod_deberta_glue.sh` |
| Memory ablation | `additional_experiments/run_memory.py` | `additional_experiments/scripts/run_memory_deberta_glue.sh` |

Top-level shortcut: `./run_glue_experiments.sh` (DeBERTa SimplexLoRA on RTE + LoRA baseline).

### Key CLI flags

- `--ft_strategy {LoRA,AdaLoRA,DoRA,rsLoRA,LoHA,LoKR,VERA,SimplexLoRA,Full}` — adapter family
- `--lora_r --lora_alpha --lora_dropout` — standard LoRA hparams
- `--learning_rate_w` — separate LR for per-adapter scalar weights
- `--weight_decay_w` — separate WD for adapter scalar weights
- `--use_fat --fat_step --max_fat_steps --lora_extention {smart,dummy}` — SimplexLoRA rank-redistribution schedule
- `--learning_rate tuned` — pulls task hparams from `tuned_params.json` in the experiment dir

Tuned hparams: `{glue,nlg,squad}_experiment/tuned_params.json`.

## Repo structure

```
src/
  config.py         ModelArguments / DataTrainingArguments / TrainingArguments (HfArgumentParser dataclasses, GLUE task keys)
  utils.py          PEFT-config factory per ft_strategy, run-name helper, param counting, seed
  optimizers.py     custom optimizers (AdamW variants, GradientDiffSGD, taia, adam-sania)
  llama_utils.py    LLaMA-specific PEFT wiring
peft/               vendored HuggingFace PEFT fork with SimplexLoRA + scalar-weight changes in tuners/lora/layer.py
glue_experiment/    run_glue.py + utils_glue.py + scripts/{deberta,llama3} + tuned_params.json
nlg_experiment/     run_nlg.py + utils_nlg.py + scripts + tuned_params.json
squad_experiment/   run_squad.py + utils_squad.py + scripts + tuned_params.json
run_experiment/     LLM fine-tuning: config.py, config_ft.py, main_llm.py, train.py, utils_llm.py, run_experiment.py, qwen.sh
additional_experiments/
  run_dotprod.py    adapter dot-product diagnostics
  run_memory.py     memory profiling
  dotprod_data/     raw DeBERTa-MNLI dot-product logs
  memory_data/      raw memory measurements at various (rank, batch) combos
  figures/          paper figures (PDF + PNG)
  visualization.ipynb
  scripts/
logs/parse.py       wandb/log parser
run_glue_experiments.sh   top-level smoke runner
requirements.txt
rank_chart.png      paper figure (top-level)
```

## Work direction

Refactoring + conference-prep pass. Priorities in rough order:

1. **Make repo paper-linkable** — clean entry points, reproducible scripts for every table/figure in the paper, README pointing to them.
2. **Naming hygiene** — `# ICLR KAWASAKI` help strings on `compression_*` / `K_compress` / `b` flags (`src/config.py:417–432`), typo `lora_extention` (should be `extension`).
3. **Dead-code sweep** — `compression_*`, `K_compress`, `b`, `use_rand`, `taia`/`adam-sania` optimizer branches: confirm which are paper-relevant vs leftover.
4. **Vendored `peft/` slim-down** — keep only the SimplexLoRA-relevant deltas, document them in `peft/README.md` or a top-level patch note.
5. **Tuned hparams** — ensure `tuned_params.json` in each surface matches what the paper reports; add a script to regenerate them.
6. **Reproducibility** — pin seeds in default scripts (currently `seed in {18, 52, 1917}` etc.), document expected metrics per task.

### Known rough edges

- `glue_experiment/run_glue.py:53–58` and parallel blocks in `nlg`/`squad` runners do silent strategy rewrites between adapter families — needs a comment or refactor.
- `src/config.py:411–415`: `k` / `learning_rate_w` doc strings still reference the predecessor name; rewrite for SimplexLoRA.
- `additional_experiments/figures/tmp.pdf` — stray artifact.
- LLM runner (`run_experiment/main_llm.py:284`) is the only place `ft_strategy == "SimplexLoRA"` branches in the LLM path — verify parity with the GLUE/NLG/SQuAD branches.

## Rules

- **CLAUDE.md language**: always English. Chat with user in their language.
- **Track current work**: keep the "Work direction" section above up to date.
- **Vendored peft**: edit `./peft/src/peft/tuners/lora/layer.py` for adapter changes; reinstall with `pip install ./peft` after edits.
- **No global installs**: always use the project venv.
- **No WeightLoRA mentions** in user-facing docs/README/paper artifacts. Internal code symbols can stay until refactor lands.
- **Conference prep**: every experiment script must be runnable end-to-end from a clean checkout with documented expected output.

## Changelog

- **2026-05-14**: CLAUDE.md initialized for conference-prep refactor pass.
