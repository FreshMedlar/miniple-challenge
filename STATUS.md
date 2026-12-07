# STATUS — read this first

Last updated: 2026-12-07, ~14:45 UTC — the 3B screening run is **complete**
(18,310 steps = 2,999,910,400 tokens, 21 h 3 min, no crash/resume). Result
recorded in `docs/EXPERIMENT_LOG.md` (2026-12-07 entry); full run harvested to
gitignored `artifacts/screening_3b_lr9x/` with a SHA256 manifest. The rental
wrap-up now waits only on the student's stop-vs-destroy decision.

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
| Fused P2/P3 (3090, FP32 like-for-like) | forward 1.55e-7 / backward 5.43e-7; TF32 floor ~5e-3 |

## Next steps (in order)

1. **Rental wrap-up:** the student chooses stop vs destroy (recommend **stop**
   — fixed cost either way; the instance holds nothing irreplaceable anymore:
   the run is harvested locally with SHA256s). Their standing instruction:
   they decide only after the harvest is confirmed complete — it is.
2. Optional follow-up analysis if the student wants it: post-hoc LR
   sensitivity on the harvested checkpoints (e.g. short continuations from
   `stage1_end.pt` at lower LRs) to test the "9× was too hot for the full
   budget" hypothesis — a proposal, not a started experiment.
3. Keep `artifacts/box-logs-2026-12-06/` (session log mirror) and
   `artifacts/screening_3b_lr9x/` (harvest) out of git; the small records
   (`metrics.jsonl`, `manifest.json`, `_host/`) are the report material for
   the final submission.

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
