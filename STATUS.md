# STATUS — read this first

Last updated: 2026-12-07, ~17:30 UTC — **the rental is fully harvested and
verified; the student is destroying the instance.** Complete record: 3B
screening run (final val CE 3.0180 vs baseline 3.0082, +0.0098 narrow loss),
zero-shot benchmarks (arms statistically indistinguishable), and the
length-extrapolation probes (screening flat to 65,536 = 32× the trained
window; baseline collapses past ~4k). All artifacts verified on HF +
locally (see the pre-destroy verification in `docs/EXPERIMENT_LOG.md`,
2026-12-07); nothing irreplaceable was on the box.

## Situation

- Primary track **A** (lower loss at equal tokens). **The registered
  comparison is finished: screening @ its probe-tuned 9× LR (5.4e-3) LOSES to
  the GQA baseline by +0.0098 CE at the full 3B-token budget.**
  - Final val CE **3.0180228278040886** (ppl 20.45) vs frozen baseline
    **3.0082439556717873**.
  - Step-matched gap trajectory (74 common evals): +0.83 peak early (WSD cost
    at 9×), settles ~+0.02 by 819M, **+0.0015 minimum at 1.88B**, widens to
    ~+0.02 mid-decay (baseline decays faster: −0.1529 vs −0.1176 from step
    13k), recovers to **+0.0098** in the final LR→0 stretch.
  - Honest reading: the pilot-stream bracket (6.55M-token arms, optimum 9×–12×)
    did **not** optimize the full budget — short-probe LR optima don't
    transfer. This bounds the probe methodology, consistent with the 6600 XT
    drift and the nano pair (GQA ahead ~0.055 at 27×). It does **not** prove
    the architecture itself is worse: the arm tested is architecture + its
    probe-tuned schedule; a screening run at a lower peak LR is an open,
    untested variant (a full-budget LR sweep was unaffordable on one 3090).
- Run facts: launched 17:34:12 UTC Dec 6, finished 14:37 UTC Dec 7 on the
  rented 3090; ~40.8k tok/s stable / ~37.8k tok/s in full-softmax decay;
  peak 22.72–22.80 GiB; grad norms 0.15–0.5 (no instability at 9×);
  milestones on schedule (mix switch 9,155; decay+full softmax 12,817;
  pool 10,240→14,336 at ~10,510, identical in both arms); all checkpoints
  saved (`init.pt`, `mix_start.pt`, `stage1_end.pt`, `final_l3_mix.pt`,
  `latest.pt`). Data A/B preconditions held (all six SHA256s matched before
  launch).
- W&B: the flaky egress broke the heartbeat mid-run (dashboard briefly said
  "crashed"); the local transcript stayed complete and the client synced it
  at exit — the dashboard run `screening_3b_lr9x` now carries the full
  history. `metrics.jsonl` was authoritative throughout.
- Session context (2026-12-06 entries (1)–(5) + 2026-12-07 in
  `docs/EXPERIMENT_LOG.md`): LR bracket on the pilot stream (optimum 9×–12×,
  50M continuation 5.6650), fused core GPU-verified (TF32-floor disclosure),
  KV decode GPU-verified (screening 4.92 vs GQA 2.90 ms/token, diff 0.0),
  nano matched pair two seeds (GQA wins ~0.055 at 27×), cudagraphs refuted
  on GA102, eager screening fits only mb1, fused mb8 20,987 tok/s (3.5×).
- Upstream `main` merged locally (`586fe12`, 2026-12-07): the instructor's
  verified three-part prepared-3B corpus download (`scripts/download_data.py`,
  release tag `data-3b-v1`, `data_distribution.json`,
  `docs/DATA_ATTRIBUTION.md` + `docs/licenses/`, 15 offline downloader tests)
  plus doc/comment-only edits. Clean merge, no conflicts. `baselines/` and the
  frozen validation/tokenizer are untouched, no scoring file changed
  behaviour, and all session work (including the `model.py`/`train.py`
  changes) survived intact. Nothing to re-run: the recorded numbers do not
  depend on how the corpus is obtained. `data/ultrafineweb_3b` stays absent
  locally by choice (~12 GB); the corpus was only ever needed on the box.
- Weights are gitignored, never push. `main` carries the complete session
  record; the box checkout is pulled level with it.

## Key numbers (3090, canonical stream unless noted)

| Measurement | Value |
|---|---|
| **Screening @9× 3B run — final val CE** | **3.0180228278040886** @ 2,999,910,400 tokens (ppl 20.45; baseline 3.0082439556717873; gap +0.0098) |
| Screening @9× run wall time / throughput | 21 h 3 min; ~40.8k tok/s stable, ~37.8k tok/s full-softmax decay; 22.8 GiB peak |
| Decay-phase gap (step-matched) | +0.006 @13k → +0.021 peak @17k → +0.0098 final |
| Full-preset LR bracket (pilot stream, 6.55M tok/arm) | 1× 6.7346, 3× 6.3688, 6× 6.2116, **9× 6.1814**, 12× 6.1840, 27× 6.2566, 81× 6.2386, 104× 6.2204 |
| 9× continuation (pilot, 50M tokens) | final val CE 5.6650, 20.5k tok/s |
| Nano matched pair @27× (seeds 1337/1338) | GQA 5.8829/5.8784 vs screening 5.9358/5.9377 (GQA +0.055) |
| KV decode (b=2, 512 prompt, eager+graph) | GQA 2.90 ms/tok; screening 4.92; cached-vs-fresh diff 0.0; caches 37.7/188.7 MB |
| **Zero-shot benchmarks (final ckpt, frozen harness)** | **All 8 acc/acc_norm deltas within ±0.009 (≤ ~1 stderr, mixed signs): statistically indistinguishable from baseline.** e.g. hellaswag acc 0.29695 vs 0.29466; piqa acc 0.64363 vs 0.64853. lm_eval 0.4.13 vs baseline's pinned 0.4.14.dev0 (disclosed); torch/tokenizers/datasets/flash_attn identical. |
| **Length extrapolation (training-stream diagnostic, bins of 512)** | Mean CE: at 8192 **screening 3.0202 flat vs baseline 3.3390**; at 16384 **screening 3.0299 (bins 2.84–3.19, no position trend) vs baseline 4.4891 (bins climb 3.15→4.97→6.24 at 4k–15.9k; gap −1.46 CE)**. Screening-only collapse search on a fresh window family: **flat through 65,536 = 32× trained (means 2.86–2.96, no position trend; windows all saturate past 32k)**. Crossover just past trained 2048; baseline wins within it (+0.0143). Mechanism: 19/144 heads learned windows >2048 (max 19,313, r up to 11.3) — free per-head scalars, init 2048/256, not capped; no softmax dilution. |
| Fused P2/P3 (3090, FP32 like-for-like) | forward 1.55e-7 / backward 5.43e-7; TF32 floor ~5e-3 |

## Next steps (in order)

1. **Rental closed:** the instance is destroyed by the student in their
   vast.ai panel after the pre-destroy verification (all artifacts on HF +
   locally; `docs/EXPERIMENT_LOG.md` 2026-12-07 records the file-by-file
   hash check).
2. Remaining coursework (all local, no GPU needed): fill
   `templates/result.json` from the recorded numbers (CE +
   `benchmark_outputs`; optionally the length-probe diagnostics),
   review/submit `REPORT.md`, and the brief demonstration.
3. Optional future follow-up (would need a new rental): matched decay
   continuations from the harvested `stage1_end.pt` at lower LRs to
   isolate the schedule confound — a proposal, not a started experiment.

## Open caveats

- Single-seed evidence (seed 1337) for the 3B comparison; the nano pair is
  two-seed. Platform drift is real: long runs do not transfer across GPUs
  (6600 XT vs 3090, +0.234 CE on the nano probe); throughput comparisons are
  valid only within a same-session matched pair.
- The screening 3B number was produced at the probe-tuned 9× LR; the
  architecture's full-budget LR optimum is unknown. The A-track verdict
  "screening loses by +0.0098" is specific to this arm.
- Fused-core numerics: deviates from eager at the TF32 scale (~1e-3/op); the
  P2/P3 gates bind only in like-for-like precision. Disclose wherever a
  fused-core number appears. All screening arms train through the fused core.
- Inductor cannot compile the screening cached-decode graph (max-autotune);
  decode runs eager+graph. GQA compiles (1.26 ms/tok).
- `train.py` differs from control revision `ab78ea3` (init.pt + log line +
  reservoir wiring removed); disclosed software difference, inside the timed
  region for Track-C comparisons.
- `test_prepare_data` still cannot run under the student's local pyenv
  python (missing `tokenizers`); run suites in the box venv.
- Checkpoints from reservoir-bank-enabled lineage (2026-12-02 nano run)
  resume only on `preserved-candidates`; baseline/screening checkpoints
  restore on `main`.
