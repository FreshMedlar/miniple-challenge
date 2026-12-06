# STATUS — read this first

Last updated: 2026-12-06 — monitoring tooling only: an optional W&B mirror
and a progress watchdog, added before a planned 10+ hour rental. Nothing
scientific changed. Earlier state (2026-12-02): fused core GPU-verified, nano
stability run trained, inactive candidates moved to `preserved-candidates`.
Keep this file short and current; full history and reasoning:
`docs/EXPERIMENT_LOG.md`.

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
- Monitoring is now three rings: on-box record (`metrics.jsonl`/`status`/
  `train.log`), off-box W&B mirror (`--wandb online|offline`, `tracking.py`,
  default off), and a progress watchdog (`scripts/watch_run.py`, exit 2 on
  staleness/stuck step/reported failure/low disk). W&B is a mirror only: a
  failure prints one warning and never stops training.
- The scaled vehicle (`scaling/train_scaled.py`, the nano/P0-P4 arm) now has
  periodic checkpoints and resume: `--checkpoint-minutes` (default 20) writes
  `<out-dir>/latest.pt` with weights, optimizer, loader positions, RNG and
  schedule, and `--resume` continues it, refusing a mismatched geometry,
  schedule or data file by name. So a lost instance costs the interval, not the
  arm. Resume equivalence is tested on CPU (killed run vs uninterrupted run,
  per-step losses equal).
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
4. ~~Add a KV-cache decoding path~~ **done 2026-12-06** (CPU-verified); next
   GPU session should confirm cuda-graph decode + measure per-token latency
   against the GQA baseline, then the benchmark harness can use it.
5. **P5:** ask the professor for the full-run allocation on the screening
   candidate — tuned schedule pre-registered, tuning budget disclosed, and
   the fused-core disclosure attached (P2/P3 records + the nano stability
   run as evidence the path works; the TF32-scale deviation from eager is
   the stated numerical tolerance).
6. Next rental: follow `docs/VAST_3090.md` §8 — rebuild the pilot stream on
   the box (~15 min, hash-gated), then P0–P4 in one uninterrupted session.
   For the 10+ hour run: `docs/BOX_CHECKLIST.md` is the once-per-instance
   do-list (commit and push first — `vast_provision.sh` now defaults to this
   fork's `main`, which is the only ref carrying `tracking.py`,
   `watch_run.py` and the scaled-vehicle checkpoint/resume). Add
   `--wandb online` after one `wandb login`, keep `watch_run.py` polling from a
   synced copy, and set `--checkpoint-minutes` (default 20) to what you can
   afford to lose; `--resume <out-dir>/latest.pt` continues the same
   trajectory.

## Open caveats

- Single-seed, nano-scale, development-set evidence only.
- Screening's KV-cache decoding path is **CPU-verified, GPU-unverified**: FP32
  per-head keys/values, dense cache with a hard window mask (exact, since the
  cosine reaches zero). Cached prefill and single-token decode match the
  fresh-window forward; the CUDA-graph/`inference.KVGenerator` half and any
  per-token latency number have not run on a GPU. Cache is ~5x the GQA
  baseline's (94 MB vs 19 MB per 2048-token sequence at the full preset).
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
- The W&B mirror is CPU-tested against a stub only: no call has reached the
  real service from this machine, and `train.py`'s `main()` (as opposed to
  `scaling/train_scaled.py`) is only parser-checked locally. Confirm both with
  one short run at the start of the next rental, before leaving a long job
  unattended.
- Throughput comparisons are valid only within a same-session matched pair
  (the 54k tok/s fused nano number has no same-session eager pair yet).
