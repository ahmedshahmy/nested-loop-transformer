# Nested Halving Loop Schedules for Weight-Tied Transformers

Code, results, logs and paper for: **"Loops Within Loops: Nested Weight-Sharing
Schedules for Transformers on Modular Arithmetic"** (Ahamed Shahmy, 2026 —
arXiv submission in progress — source `paper/paper.tex`, compiled PDF `paper/paper.pdf`, submission guide `paper/SUBMIT_ARXIV.md`. Code released at github.com/ahmedshahmy/nested-loop-transformer).

**Idea (from a hand sketch):** a transformer organised in groups of 5 layers, wrapped
in *nested* loops whose repetition counts halve with depth (10 layers → 4, 2;
15 layers → 8, 4, 2). Raw nesting fails to converge on hard tasks; two fixes
(ReZero-gated residuals — the essential one — plus optional schedule embeddings)
make it reach 100% on modular addition a+b mod 307 on 4/5 seeds in 8k steps,
above a plain 5-layer baseline (≤91.7% any seed) and a param-matched 10-layer
transformer (chance).

**Headline results** (test accuracy, p=307, 8k steps unless noted):

| Model | params | acc |
|---|---|---|
| plain 5-layer baseline | 1.07M | 70.5–91.7% (5 seeds; mean 79.2%) |
| plain 10-layer (param-matched) | 2.06M | 0.3% |
| nested loops v1 (raw) | 2.01M | 1.4% |
| nested loops v2 (ReZero gates) | 2.06M | **100% ×4 seeds**, 40% (seed 4; 71.6% @16k, climbing) |
| ablation: pass-emb only (no ReZero) | 2.06M | 0.4% |
| ablation: ReZero only | 2.06M | 100% |

**Quick start** (Apple MPS or CPU; ~3–30 min per run):
```
pip install -r requirements.txt
python looped_transformer.py     # exp 1: uniform loop x2 vs baseline
python nested_loop.py --groups 2 --mode nested --mod 307   # nested halving schedule (v1)
python v2_improved.py --groups 2 --mode nested             # v2 (ReZero gates) -> 100%
python submit_experiments.py     # ablations + 5 seeds + 16k baseline (paper tables)
python make_figures.py           # regenerate paper/fig_curves.png
```
All result JSONs (`results*.json`, `SUMMARY.json`) and raw logs (`*.log`) are
committed; checkpoints are git-ignored (reproducible via the scripts).
Negative results included: sparse-coverage moduli (p=1009/9973), G=3 fully-nested
(74 passes), 10-bit parity.

---

# Development log (chronological)

# Looped Transformer — from Ahamed's sketch

**Template (hand sketch, 2026-12-19):** a 5-layer transformer stack with a recurrent
"loop ×2" applied around it — the same 5 layers fed through twice (weight-tied),
i.e. a *looped* transformer.

## Files
| File | What |
|---|---|
| `looped_transformer.py` | Model + trainer. `LoopedTransformer(d, heads, depth=5, n_loops, tie)`; modular-addition experiment; variants A/B/C |
| `exp2_lowdata.py` | Experiment 2: same model, only 2k training samples |
| `exp3_bigmod.py` | Experiment 3: harder modulus (P=307, 120k samples) |
| `results.json`, `results_exp2_lowdata.json`, `results_exp3_bigmod.json` | Full results + per-500-step histories |
| `SUMMARY.json` | One-table summary of all three experiments |
| `exp1_curves.png`, `exp2_exp3_curves.png` | Training curves |
| `ckpt_*.pt` | Saved weights per variant/experiment |
| `train_run.log`, `exp2_run.log`, `exp3_run.log`, `*.jsonl` | Raw logs |
| `exp3_P9973_abandoned_memorization.log`, `exp3_P1009_unlearnable.log` | Negative-result logs (kept deliberately) |

## Variants (same data/optimizer per experiment)
- **A** baseline: 5 layers, 1 pass — 1.02M params
- **B** loop ×2, **weights tied** (the sketch): 5 layers, 2 passes, shared weights — 1.02M params
- **C** loop ×2, **untied**: 10 layers, 2 passes, separate weights — 2.01M params (depth control)

## Results (test accuracy, mod-p addition a+b)
| Experiment | A baseline | B loop tied | C loop untied |
|---|---|---|---|
| 1. p=101, 50k train, 15k steps | **100.0%** | 99.7% | 99.7% |
| 2. p=101, **2k** train (low data) | 25.6% | **26.2%** | 22.7% |
| 3. **p=307**, 120k train, 10k steps | **90.6%** | 1.1% | 26.1% (still climbing — mid-grokking) |

## Findings
1. **Easy regime (p=101):** the task is saturated — all variants ≈100%. Looping costs
   nothing in parameters (B = A in size) and matches baseline accuracy.
2. **Low-data regime:** everything memorises (train loss → 0, test ~25%). The weight-tied
   loop is *marginally* the best generaliser (26.2% vs 25.6% vs 22.7%) — consistent with
   weight sharing acting as a regularising inductive bias — but 2k samples is simply too few.
3. **Hard regime (p=307):** with a fixed 10k-step budget, looping **hurts convergence**:
   baseline 90.6% ≫ untied 26.1% ≫ tied 1.1%. C was visibly mid-phase-transition
   (loss 5.7→1.6, acc 0.3%→28% around step 5–6k) — grokking-style learning happens but
   needs many more steps. Tied weights appear to slow optimisation the most on hard tasks.
4. **Negative results kept:** p=9973 (100k samples ≈ 0.1% pair coverage) and p=1009
   (200k ≈ 20% coverage) never left chance level (loss ≈ ln P) for any variant —
   modular addition only becomes learnable when training data covers the pair space well
   enough, regardless of architecture.

## Reproduce
```
python looped_transformer.py          # exp 1 (~25 min on M1 Max MPS)
python exp2_lowdata.py               # exp 2 (~15 min)
python exp3_bigmod.py                # exp 3 (~16 min)
```


---

# Update 2026-12-19 (same day): nested "loops inside loops" (Ahamed's clarification)

The sketch's loops are **nested with halving counts**, not one uniform loop:
G groups of 5 layers; loop level k wraps the first (G−k+1) groups and repeats 2^k times
→ stated per-group counts: first group 2^G … last group 2 (10 layers → 4, 2; 15 layers → 8, 4, 2).

Two semantics implemented in `nested_loop.py`:
- **flat** — each group's passes run contiguously: G=3 → group passes [8, 4, 2] (14 passes)
- **nested** — true loop nest, counts multiply: G=3 → effective [64, 8, 2] (74 passes); G=2 → [8, 2] (10 passes)

## Experiment 4 results (test acc)
| Model | params | p=101 | p=307 (8k steps) |
|---|---|---|---|
| Baseline 5-layer (exp 1/3) | 1.0–1.1M | 100% | **90.6%** |
| G2 flat [4,2] | 2.06M | — | 6.5% |
| G2 nested [8,2] | 2.01M | 80.1% | 1.4% |
| G3 flat [8,4,2] | 3.05M | — | 3.9% (best 9.2%, unstable mid-grokking) |

## Finding (strong)
On the hard task, **the deeper the loop nesting, the worse the convergence** under a fixed
step budget: baseline 90.6% ≫ G2-flat 6.5% ≫ G3-flat 3.9% ≫ G2-nested 1.4%. Gradient
signal through many repeated applications of the same weights degrades optimisation —
consistent with the earlier tied-loop result (1.1%). On the easy task (p=101) nested G2
still learns (80%), just slower than baseline. **Verdict: the halving-nested-loop template
is a beautiful weight-sharing architecture, but plain 5-layer wins on hard arithmetic at
practical training budgets.** It may still pay off where parameters are the constraint
(long-context / algorithmic unrolling) rather than steps.

Files: `nested_loop.py`, `results_nested_*.json`, `ckpt_G*_*​.pt`, `*_G2_*.log` / `flat_G*.log`.


---

# Update 2026-12-19 (later): fair comparison vs mainstream + v2 fixes → 100%

## Exp 5 — head-to-head, matched budget (p=307, 120k samples, 8k steps, batch 512, lr 3e-3)
| Model | params | test acc |
|---|---|---|
| base5 — mainstream 5-layer transformer | 1.07M | 70.5% (90.6% at 10k steps) |
| plain10 — mainstream 10-layer, param-matched to looped models | 2.06M | 0.3% (stuck at chance) |
| v1 G2-flat loops [4,2] | 2.06M | 6.5% |
| v1 G2-nested loops [8,2] | 2.01M | 1.4% |
| v1 G3-flat loops [8,4,2] | 3.05M | 3.9% |

→ Raw nested looping was WORSE than the mainstream baseline, but comparable to (flat) or
better than the parameter-matched plain-deep model, which never grokked in budget.

## Exp 6 — v2 (`v2_improved.py`): two literature-backed fixes
1. **Pass embedding** (Universal-Transformer-style): learned vector per schedule position
   added to the hidden state → the net knows WHICH loop pass it is on.
2. **ReZero-gated residuals**: learnable scalar on every residual branch, init 0 → the
   repeated stack starts near identity and cannot compound/distort the stream.
3. (+ optional **loop curriculum**: ramp schedule depth over first 30% of steps.)

| Model | params | test acc @8k steps |
|---|---|---|
| v2 G2-nested (pass-emb + ReZero) | 2.06M | **100.0%** (99.9% by step 5.5k) |
| v2 G2-flat | 2.06M | **100.0%** |
| v2 G2-nested + curriculum | 2.06M | **100.0%** |

## Verdict
With the fixes, the nested-loop template BEATS the mainstream 5-layer baseline on this
task at matched budget (100% vs 70.5% @8k; baseline needed 10k+ steps for 90.6%) and
crushes the parameter-matched plain 10-layer (0.3%). Caveats: one task, one seed, small
scale — grokking timing is seed-sensitive; verify across seeds/tasks/scale before
claiming generality.

Files: `fair_compare.py`, `v2_improved.py`, `results_fair.json`, `results_v2_*.json`,
`fair_run.log`, `v2_*_run.log`, `ckpt_v2_*.pt`.


---

# Update 3 — validation round (Exp 7–10) + paper draft

| # | Experiment | Result |
|---|---|---|
| 7 | **Multi-seed** (seeds 0/1/2), p=307, 8k steps | v2 nested: **100 / 100 / 100%**; baseline: 70.5 / 74.3 / 91.7% (mean 78.8%) |
| 8 | **Scale**: G=3 fully nested (15 layers, 74 passes/step), 4k steps | **0.3% — FAILED** (chance plateau; depth of tying is the limit) |
| 9 | **Parity** (10-bit), both models | **NULL** — loss flat at ln2; not discriminative at this scale |
| 10 | **p=101 sanity**, v2 nested | **100%** (v1 was 80.1%) |

Verdict for the paper: the core claim survives multi-seed validation (3/3 seeds 100% vs
baseline mean 78.8%); boundaries (G=3 nesting depth, parity) reported honestly as
negative/null results. Wall-clock honesty: v2 costs ~6× per step vs baseline (908s vs
147s / 8k steps) — the win is steps-to-converge & parameter-efficiency vs param-matched
depth, not wall-clock.

**Paper draft:** `paper/paper.tex` (LaTeX, Overleaf-ready; ~5pp empirical note).
Title: "Loops Within Loops: Nested Weight-Sharing Schedules for Transformers on
Modular Arithmetic". Verified citations: UT (1807.03819), DEQ (1909.01377), ALBERT
(1909.11942), Grokking (2201.02177), ReZero (2003.04887), Fan et al. ICLR 2025
(2409.15647), looped-transformer survey (2611.35712 — authors TBD).


---

# Update 4 — submission-quality round (Exp 11)

**Ablation (2×2, seed 0, p=307, 8k steps):** neither (v1) 1.4% | pass-emb only 0.4% |
**ReZero only 100%** | both 100% → zero-init residual gates are THE fix; pass embeddings
redundant when ReZero present.

**Extended seeds (p=307, 8k steps):** v2 nested = 100/100/100/100/**40**% (seeds 0–4;
seed 4 mid-transition); baseline = 70.5/74.3/91.7/85.2/74.3% (mean 79.2%).

**Longer-budget baseline (16k-step one-cycle, seeds 0–2):** 81.8/82.8/75.9% (mean 80.1%)
— doubling the budget did NOT unlock 100% for the baseline.

**Seed-4 continuation (16k steps):** 71.6%, still climbing, non-monotonic (58% @2.5k →
back to chance → re-climb). Reported in the paper as a boundary condition, not hidden.

Figure: `paper/fig_curves.png` (3 panels: seeds, ablation, longer-budget baseline).


---

# Update 5 — paper v2 (submission-quality draft)

`paper/paper.tex` rewritten with: 2×2 ablation table (ReZero = essential fix;
pass-emb alone 0.4%), 5-seed table (v2: 100×4 + 40% s4; baseline 8k: 70.5/74.3/91.7/
85.2/74.3; baseline 16k: 81.8/82.8/75.9), hard-seed-4 boundary section, figure
(`paper/fig_curves.png`, 3 panels), reproducibility appendix (full hyperparameter
table + wall-clock), verified citations incl. Le et al. 2026 survey (2611.35712).
Honest claim: "nested loops + ReZero gates make deep weight tying trainable where
plain depth fails" — not "faster than mainstream" (wall-clock ~6×/step).
