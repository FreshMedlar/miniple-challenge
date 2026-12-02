# STATUS — read this first

Last updated: 2026-12-02 (evening) — after the second rental session: the
fused core was GPU-verified and trained a nano stability run, and the
inactive candidates moved to the `preserved-candidates` branch. Keep this
file short and current; full history and reasoning: `docs/EXPERIMENT_LOG.md`.

## Situation

- Primary track **A** (lower loss at equal tokens). **One active candidate:
  screening** — the Multiscreen attention implementation (`--screening`,
  `screening.py`; full-scale 152,392,240 params, +4.0% over the GQA
  baseline). The reservoir and distillation candidates now live on the
  `preserved-candidates` branch (moved 2026-12-02); nothing on `main`
  references them.
- Screening state: CPU-tested, and **the fused core is now GPU-verified**.
  The first-ever GPU compile found and fixed a real kernel bug (dkv backward
  missing its `R`/`W` pointers; commit `5854fcf`). P2/P3 passes all gates in
  a like-for-like FP32 comparison (forward 1.55e-7, backward worst 5.43e-7,
  bitwise-deterministic); under training numerics (TF32 on both sides) the
  comparison sits at the TF32 floor (~5e-3) — a disclosure item, not a bug.
  A full-budget nano run with the fused core trained cleanly on the rented
  3090 (54,026 tok/s steady, 2.24 GiB peak, no NaN/OOM).
- **The matched-LR control remains the decisive outstanding experiment** —
  GQA at the same 27× schedule (`nano-control-lr162`). Without it the −1.11
  nano result is uninterpretable, and no big-run ask should be made first.
- 3090 rental: the second instance (`63706103`) delivered a full working
  session — provisioning, environment pin, on-box data rebuild, P2/P3 probe,
  nano run, harvest — and was then stopped by the student; everything
  scientific was harvested first, so it can be destroyed. The runbook
  (`docs/VAST_3090.md`) is now measured: pilot-stream rebuild on the box
  takes ~15 min (~600k tok/s; L3 decay fetches need retry budget), and the
  P0–P4 commands no longer carry `--no-reservoir`.
- Full 3B run: **no GPU allocation granted yet.** Actual local hardware is
  the RX 6600 XT 8 GB. Baseline control CE **3.0082439556717873** at
  2,999,910,400 tokens (usable unchanged only if the four training-stream
  SHA256s verify).
- Weights are saved under `scaling/runs/*/model.pt` — gitignored, never push.
- `main` carries this session's commits (kernel fix `5854fcf`, repo order
  `5c95fcc`, session docs) and is level with `origin/main` after the session
  push; `preserved-candidates` holds the archived candidates at `5854fcf`.

## Key numbers (nano, seed 1337, 24.9M tokens unless noted)

| Arm | Final val CE |
|---|---|
| nano-control (GQA baseline, base LR) | 6.8108 |
| nano-screening (eager, reservoir-off, 6600 XT) | 6.8373 |
| **nano-screening @ 27× plateau (lr 1.62e-2), full budget** | **5.7017** |
| nano-screening-fused-3090 (fused Triton core, 3090) | 6.7573 * |

\* stability run, **not a comparison arm**: reservoir-on vehicle default
(pre-cleanup), micro-batch 16×5, different host/torch than every other row.

Screening LR probes (40 steps, 6.55M tokens): 1×→9.047, 3×→7.243, 9×→6.616,
27×→6.369. Fused-core P2/P3 (full core shape, 3090): true-FP32 forward
1.55e-7 / backward 5.43e-7 (gates 1e-5/1e-4) — pass; TF32-vs-TF32 floor
~5e-3; bitwise-deterministic; 75 in-band threshold flips (the plan's
predicted bound).

## Next steps (in order)

1. **Matched-LR control (decisive):** GQA at the same 27× schedule
   (`nano-control-lr162`) — separates "screening helps" from "the nano
   recipe was LR-under-tuned for any architecture".
2. Optionally bracket the plateau higher (81× probe) — 27× was the best
   point tested and the sweep never turned over.
3. Second seed of control vs winner for a noise floor before scaling up.
4. Add a KV-cache decoding path, since `screening.py` raises on cached
   generation and the benchmarks need it.
5. **P5:** ask the professor for the full-run allocation on the screening
   candidate — tuned schedule pre-registered, tuning budget disclosed, and
   the fused-core disclosure attached (P2/P3 records + the nano stability
   run as evidence the path works; the TF32-scale deviation from eager is
   the stated numerical tolerance).
6. Next rental: follow `docs/VAST_3090.md` §8 — rebuild the pilot stream on
   the box (~15 min, hash-gated), then P0–P4 in one uninterrupted session.

## Open caveats

- Single-seed, nano-scale, development-set evidence only.
- Screening has **no KV-cache path** (benchmarks need the adapter first).
- `nano-screening-fused-3090` is a stability run: reservoir-on vehicle
  default, mb16×5, 3090/torch 2.8.0+cu128 — its CE is context only and not
  comparable to the eager arms.
- Raising LR 27× is a recipe change, not part of the architecture claim; the
  control must carry the same schedule before any comparison is reported.
- Fused-core numerics: it deviates from eager at the TF32 scale (~1e-3 per
  op); the P2/P3 gates bind only in a like-for-like precision comparison.
  Disclose this wherever a fused-core number appears.
- Checkpoints trained with the reservoir bank enabled (e.g. the 2026-12-02
  nano run's lineage) resume only from the `preserved-candidates` branch;
  baseline/screening checkpoints restore on `main` (unknown config keys are
  ignored by `from_checkpoint`).
- The `init.pt` write inside `train.py`'s `main()` is still GPU-unverified
  (the nano vehicle does not exercise it).
- `train.py` is modified relative to the control revision `ab78ea3`
  (`init.pt` + log line, and now the reservoir-wiring removal) — a
  disclosed software difference whose cost sits inside the timed region for
  a Track-C comparison.
- `test_prepare_data` cannot run under the student's local pyenv python
  (missing `tokenizers`); run the suite in the box venv or install the dep.
- Throughput comparisons are valid only within a same-session matched pair
  (the 54k tok/s fused nano number has no same-session eager pair yet).
