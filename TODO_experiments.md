# SimplexLoRA — Experiments TODO

Ablations + checks needed before submission. Grouped by priority.

## P0 — Reviewer-critical gaps

### 1. r_0 sweep (initial rank)
- [ ] Sweep `r_0 ∈ {2, 4, 8, 16, 32}` on MNLI/DeBERTa
- [ ] Report: final-rank distribution, val acc, param count vs LoRA at same r_0
- [ ] Check ceiling effect: at small r_0, how many adapters stuck at r=1?
- [ ] Interaction with K: redo `r_0 ∈ {4, 16}` × `K ∈ {3, 5, 7, 10}` mini-grid
- **Goal**: prove "budget-preserving" claim, show granularity tradeoff

### 2. λ (L2 reg) ablation
- [ ] Sweep `λ ∈ {0, 0.01, 0.1, 1.0, 10.0}` on MNLI/DeBERTa
- [ ] Measure: ω entropy at end of phase 4, max ω_i, val acc
- [ ] Show collapse at λ=0 (one-hot drift) — backs claim in §2.1
- [ ] Pick λ default empirically, not hand-wave

### 3. K sensitivity on Llama/Qwen
- [ ] Current §Ablation only MNLI+DeBERTa
- [ ] Repeat `K ∈ {3, 5, 7, 10, 15}`, `T=10` fixed on:
  - [ ] Llama-3.1-8B / MNLI
  - [ ] Qwen3-8B / GSM8K
- [ ] Confirm K=5 transfer across scales

## P1 — Strengthen main claims

### 4. ω init ablation
- [ ] ω init `{1 (current), uniform-random simplex, layer-prior (e.g. AdaLoRA sensitivity), one-hot}`
- [ ] Show ω=1 is robust default, not lucky
- [ ] MNLI/DeBERTa minimum

### 5. Projection method
- [ ] Already mentioned softmax tested (appendix line 553) — quantify
- [ ] Add: Euclidean (ours) vs softmax(T=0.5) vs softmax(T=2) vs KL-projection
- [ ] Val acc + ω entropy, single seed OK

### 6. Reinit strategy at rank change
- [ ] Current: Kaiming on A, zero on B (line 534+)
- [ ] Compare: (a) full reinit, (b) keep top-k SVD of old A/B, (c) zero both
- [ ] Justify appendix choice or revise

### 7. Variance bars on ablation heatmap
- [ ] Re-run 3 seeds per cell on Fig ablation
- [ ] Add std to caption or supplementary table
- [ ] Reviewer R? flagged single-seed concern

## P2 — Nice-to-have

### 8. Cost accounting
- [ ] Wall-clock training time SimplexLoRA vs LoRA vs AdaLoRA vs ElaLoRA
- [ ] Memory peak during phase 2 (projection step)
- [ ] FLOPs at inference (should be identical to LoRA since ω→1 freeze)

### 9. Layer-type breakdown
- [ ] Restrict ω to: (a) attention only, (b) FFN only, (c) all linear
- [ ] DeBERTa MRPC has fig with attention-only — extend
- [ ] Which layer family benefits most?

### 10. T (warmup-per-round) finer grid
- [ ] §Ablation says T≥15 overfits. Add `T ∈ {5, 8, 10, 12, 15, 20}`
- [ ] Decouple K·T product from K alone

### 11. Robustness to seed
- [ ] Per-seed final ω vector — measure cosine similarity across seeds
- [ ] Confirms ω learns signal not noise

### 12. Larger r_0 baseline parity
- [ ] LoRA at r=8 vs SimplexLoRA at r_0=8 — same param budget?
- [ ] If SimplexLoRA ends with Σr_i > 8·n due to ceiling, baseline unfair
- [ ] Need exact param-count column in main table

## Verification (no new runs, just audit)

- [ ] All decimal separators `.` not `,` (Llama/Qwen tables broken)
- [ ] 3-seed claim — confirm per-experiment in appendix
- [ ] Param count column accurate for all baselines
- [ ] `Phase 4` duplicate in §2.1 — relabel
- [ ] ALL/Avg row arithmetic in result tables (run `table-check` skill)

## Notes

- A100-80GB, batch sizes per appendix
- Default: `K=5, T=10, λ=?, r_0=8`
- Heatmap figure: `figures/heatmap2.png` — may need regen with seeds
- Rank trajectory figure: `figures/deberta-ranks.pdf` — keep
