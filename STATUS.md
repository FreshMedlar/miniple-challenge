# STATUS — read this first

Last updated: 2026-11-28 (after the screening LR probes). Keep this file short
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
| nano-control (GQA baseline) | 6.8108 |
| nano (reservoir, OAERC banks) | 6.7719 |
| nano-screening (baseline LR) | 6.8373 |
| screening LR probes (40 steps, 6.55M tokens) | 1×→9.047, 3×→7.243, 9×→6.616, 27×→6.369 |

## Next steps (in order)

1. LR sweep still monotone at 27× — bracket further (e.g. 81×) or stop and
   move to the decisive experiments.
2. **Decisive long-run tests:** full 24.9M-token screening run at the best
   probe LR vs control, plus the **matched-LR control** (raised LR on GQA) —
   separates "screening helps" from "recipe was under-tuned". Watch whether
   the high-LR advantage survives the decay phase (the base-LR pilot led
   early, then lost by 13M tokens).
3. Re-check curve shape: left-shift (speed effect, tracks B/C) vs lower
   plateau (real track-A gain).
4. Reservoir gates still pending: CPU falsification probe, GPU pilot.
5. Decide which candidate gets the full-run budget; ask the professor for
   allocation. Push pending commits when authorized.

## Open caveats

- Single-seed, nano-scale, development-set evidence only.
- Screening has **no KV-cache path** (benchmarks need the adapter first).
- Screening arms ran at microbatch 8×accum 10 vs control 16×5 (equal tokens
  per step; disclosed physical-chunking difference). mb16 OOMs on 8 GB.
