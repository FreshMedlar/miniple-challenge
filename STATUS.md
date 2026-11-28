# STATUS — read this first

Last updated: 2026-11-28 evening (after the full-budget 27× screening run). Keep this file short
and current: update it whenever a run finishes, a decision is made, or the
next step changes. Full history and reasoning: `docs/EXPERIMENT_LOG.md`.

## Situation

- Primary track **A** (lower loss at equal tokens). Two competing candidates,
  one main factor each; not yet combined:
  1. **Reservoir** (`--reservoir`): frozen OAERC bank in the PLE path — code
     done, gates (CPU probe, GPU pilot, full run) **not started**.
  2. **Screening** (`--screening`): Multiscreen attention — code done and
     tested; nano pilot + LR probes done; LR sweep in progress.
- Full 3B run: **no GPU allocation granted yet.** Actual hardware is the
  desktop RX 6600 XT 8 GB (not the course's RTX 3090; supplied timings do not
  transfer). Baseline control CE **3.0082439557317873** at 2,999,910,400 tokens
  (usable unchanged only if the four training-stream SHA256s verify).
- Weights are saved under `scaling/runs/*/model.pt` — gitignored, never push.

## Key numbers (nano, seed 1337, 24.9M tokens unless noted)

| Arm | Final val CE |
|---|---|
| nano-control (GQA baseline, base LR) | 6.8108 |
| nano (reservoir, OAERC banks) | 6.7719 |
| nano-screening (baseline LR) | 6.8373 |
| **nano-screening @ 27× plateau (lr 1.62e-2), full budget** | **5.7017** |
| screening LR probes (40 steps, 6.55M tokens) | 1×→9.047, 3×→7.243, 9×→6.616, 27×→6.369 |

## Next steps (in order)

1. **Matched-LR control (decisive):** GQA at the same 27× schedule
   (`nano-control-lr162`) — separates "screening helps" from "the nano recipe
   was LR-under-tuned for any architecture". Without it the −1.11 result is
   uninterpretable.
2. Optionally bracket the plateau higher (81× probe) — 27× was the best point
   tested and the sweep never turned over.
3. Second seed of control vs winner for a noise floor before scaling up.
4. Reservoir gates still pending: CPU falsification probe, GPU pilot.
5. Decide which candidate gets the full-run budget; ask the professor for
   allocation. Push pending commits when authorized.

## Open caveats

- Single-seed, nano-scale, development-set evidence only.
- Screening has **no KV-cache path** (benchmarks need the adapter first).
- Screening arms ran at microbatch 8×accum 10 vs control 16×5 (equal tokens
  per step; disclosed physical-chunking difference). mb16 OOMs on 8 GB.
