# arXiv submission package — "Loops Within Loops"

Everything needed to submit is here: `paper.tex` (source), `fig_curves.png`
(figure), `paper.pdf` (compiled preview). Upload **paper.tex + fig_curves.png**
(arXiv recompiles from source; the PDF is a convenience copy).

## Metadata (copy-paste)

**Title:** Loops Within Loops: Nested Weight-Sharing Schedules for Transformers on Modular Arithmetic

**Authors:** Ahamed Shahmy

**Category:** cs.LG (Machine Learning). Optional cross-list: cs.CL.

**Comments:** 6 pages, 1 figure, 4 tables. Code, results and logs: https://github.com/ahmedshahmy/nested-loop-transformer

**License:** arXiv perpetual non-exclusive license (default). Code is MIT (see repo LICENSE).

**Abstract (plain text, no LaTeX):**

Weight-tied (looped) transformers reuse the same layers for multiple computational
passes, decoupling parameter count from executed depth, but naive weight tying is
known to slow optimisation. We study a nested halving loop schedule: the network is
organised into groups of five layers and loop level k wraps the first G-k+1 groups,
repeating 2^k times (15 layers gives counts 8, 4, 2; when levels truly nest,
effective passes multiply). On modular addition (a+b mod p), the raw nested-loop
model converges far more slowly than a plain 5-layer transformer under a fixed step
budget (1.4% vs 70.5-91.7% test accuracy at p=307). A 2x2 ablation (schedule
embeddings x ReZero gates) shows the failure is caused by compounding residual
distortion, not by missing pass identity: zero-initialised (ReZero) residual gates
alone lift the nested-loop model to 100%, while schedule embeddings alone do not
(0.4%). With ReZero gates, the nested-loop model reaches 100% on 4 of 5 seeds
within 8k steps, whereas a plain 5-layer baseline never exceeds 91.7% on any seed
at 8k steps and plateaus at 76-83% even when doubled to 16k steps; a
parameter-matched plain 10-layer transformer stays at chance (0.3%). The fifth seed
exhibits late, unstable grokking for both architectures (71.6% at 16k steps, still
climbing) - reported as a boundary condition rather than hidden. We delineate when
nested weight sharing pays (parameter-bounded regimes where executed depth must
exceed parameter depth) and when it does not (wall-clock; unstable seeds), and
release code, schedules, checkpoints and all logs including negative results.

## Step-by-step (must be done by you, on arxiv.org)

1. **Account:** https://arxiv.org/login → register with your email, confirm it.
   Use the email you want on the paper (institutional or personal).
2. **Endorsement (the one real blocker):** first-time submitters to cs.LG need an
   endorsement from an existing cs.LG author. Options: (a) add a co-author who is
   an established arXiv cs.LG author and ask them to endorse; (b) if a co-author
   is added, they can submit on your behalf. There is no way around this for a
   first-time submitter; arXiv will prompt you for an endorser code at submission.
3. **New submission:** https://arxiv.org/user/create → "Start new submission" →
   enter the endorsement code if prompted.
4. **Upload:** drag in `paper.tex` and `fig_curves.png` (or a zip of the paper/
   folder). Click "Upload & Compile"; check the compiled PDF renders (fonts,
   table, figure).
5. **Metadata:** paste Title / Authors / Abstract / Comments above; select cs.LG;
   set license.
6. **Submit.** Moderation for cs.LG typically takes 1-2 business days; the paper
   then appears in the arXiv listing and receives its arXiv:2xxx.xxxxx ID and DOI.
7. **After acceptance:** add the arXiv ID + DOI to the repo README and to the
   paper's `\date{}` / title block if you want them printed (optional).

## Notes / honest caveats to keep in mind

- The paper is an **empirical note** on synthetic algorithmic tasks; it is not
  positioned as a main-conference contribution. A workshop (e.g. grokking /
  mech-interp / efficiency-themed) or arXiv-only is the right target.
- Do not claim "beats mainstream transformers" beyond the scoped claim in the
  abstract (parameter-matched depth + step budget; wall-clock is ~6x per step).
- If arXiv moderation asks for changes, the reproducibility appendix and the
  released logs are your defence; keep them intact.
