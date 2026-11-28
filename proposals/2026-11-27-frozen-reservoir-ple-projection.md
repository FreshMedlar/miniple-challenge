# Experiment proposal — frozen multi-timescale reservoir injected into the PLE path

Status: **DRAFT — not approved, no run started, no GPU allocation granted.**
Derived from the evidence-graded session report of 2026-11-27
(`reservoir-dynamics-report-2026-11-27.md`) and the `att_res` gradient-flow
measurements. The CPU falsification probe below must pass before any GPU
run is requested.

- Team / authors: FreshMedlar (student), working copy at course release `v1.1.0`.
- Primary track: **A** — lower loss at the same token budget.
- One-sentence research question: *Does adding a fixed, non-learned temporal
  view of token identity — a frozen multi-timescale recurrent filter over the
  token-id stream — lower final validation CE at equal tokens, for ~0.6%
  extra parameters?*
- Hypothesis and mechanism: the per-token PLE lookup (`model.py:352`) gives
  every layer a layer prompt that depends only on the current token id — it has
  no temporal context. Four frozen leaky-integrator reservoirs over the
  token-id stream (τ ≈ 20 / 60 / 200 / 500 steps) produce, per position, a
  deterministic nonlinear summary of recent token history; a small trainable
  projection injects that summary into the existing per-layer PLE channel space
  (18 × 64 = 1152). Nothing inside the recurrence is trained.
- Primary metric and exact success criterion: final full-vocabulary
  next-token CE on the frozen 128×2048 validation protocol after exactly
  **2,999,910,400** predicted tokens, compared with the supplied control
  **3.0082439556717873**. Success = candidate CE below the control by more
  than run-to-run variability; a smaller difference is inconclusive per
  `docs/TRACKS.md`. One seed is labelled *preliminary* by rule.
- Control and treatment: control = supplied assignment baseline, usable
  unchanged only after all four training-stream SHA256s in
  `baselines/3b/data.sha256` verify against the canonical manifest; otherwise
  run an unchanged control on this corpus. Treatment = identical code plus the
  frozen reservoir bank and projection (one main factor). Held fixed: data,
  tokenizer, source order, mixture, token accounting, seed 1337, batch,
  optimizer, learning-rate schedule.
- Parameters (verified against the constructed model, not just arithmetic):
  - Frozen reservoir bank: 4 × (64×160 `W_in` + 160×160 `W_rec`) = **143,360**
  - Trainable projection 640 → 1152 = **737,280**; RMSNorm gain over the
    concatenated states = **640**
  - Addition = **881,280** → **total = 147,377,296**
    (trainable 147,233,936, frozen 143,360), inside the band
    131,846,415–161,145,617; headroom consumed **6.02 %**.
  - The ±1 token expansion is an int8 buffer (32,768 × 64, ≈2 MB) regenerated
    deterministically at construction — no stored parameters, declared as a
    fixed transform of `input_ids`.
  - Expected peak VRAM: **to be measured in the pilot** (see GPU below).
- Starting seed or checkpoint: seed **1337**, random initialization, no
  pretrained weights and no downloaded checkpoint (A starts from scratch).
  The reservoir bank is randomly initialized and frozen at creation — a
  declared frozen, non-pretrained component; its parameters are reported under
  total and deployed.
- Data sources/revisions, tokenizer, splits, mixture, repeat exposure:
  unchanged corpus — the four streams pinned by `baselines/3b/data.sha256`
  (`stage1_l2.bin`, `decay_l2.bin`, `decay_l3_qa.bin`, `decay_l3_style.bin`),
  reconstructed with the pinned `prepare_data.py`; frozen tokenizer (32,768);
  document-disjoint splits; single pass, no repeats, no mixture change, no
  extra targets.
- Training token budget, evaluation grid, learning-rate schedule: exactly
  2,999,910,400 predicted tokens = 18,310 updates × 163,840; validation on the
  250-update grid (40,960,000 tokens) plus the exact final budget; schedule and
  optimizer (Muon + AdamW groups) unchanged from the baseline config.
- GPU model/allocation, estimated per-run and total GPU-hours: **allocation
  not yet granted.** Actual hardware: `medlar-desktop`, AMD Radeon RX 6600 XT
  (8 GB) via ROCm (torch 2.9.1+rocm6.4). This is **not** the documented RTX
  3090, so the course's 10.6 h/run figure does not transfer; per-run hours on
  this GPU are unknown and will be measured with a timed reference before any
  full run is requested. Planned total: pilot + 1 full candidate + 1 full
  ablation (+ an unchanged control run only if the data hashes do not verify).
- Pilot, correctness check, and ablation:
  1. **CPU falsification probe (~1 h):** precompute reservoir states over
     ~50M training tokens; fit ridge/logistic regression from K-gram token
     context vs. K-gram + reservoir states → next-token probe CE. If the
     states do not move the probe, stop and report the negative result; no
     GPU run can rescue the idea.
  2. **GPU pilot ≈ 150M tokens**, candidate vs matched control, decided by the
     pre-registered rule below.
  3. **Correctness checks added with the implementation:** causality (state at
     *t* uses ids ≤ *t*); resume equivalence with a dedicated
     `torch.Generator` and registered buffers; microbatch invariance
     (h₀ = 0 per 2048-token window); trainer parameter count matches the
     declared arithmetic.
  4. **Ablation:** a fixed random projection of the same token ids, same
     output width (1152), same injection point and same parameter cost, with
     **no recurrence** — isolates temporal filtering from extra frozen input
     width. Reservoir input conditioning (input-gain calibration, wider fixed
     input expansion, frequency-based conditioning) is folded into the one
     main factor, not a second one.
- Stopping conditions and target-checkpoint saving: stop before any GPU run
  if the CPU probe fails; stop after the pilot if the candidate does not beat
  its matched control by more than pilot noise — preserve the negative
  result either way. Stock `latest.pt` every 1,000 updates plus the
  exact-budget final checkpoint with SHA256. A null result is pre-declared
  acceptable and reportable.
- Final evaluation / untouched test plan: frozen evaluator only —
  full-vocabulary next-token CE on `baselines/validation/val_l2.bin`,
  128×2048, position-0 targets, via the stock eval path;
  `scripts/verify_artifacts.py --checkpoints none` for the frozen references
  and full artifact verification at the end; raw and normalized benchmark
  accuracies reported under their correct names; equal-token CE-vs-tokens
  curve and the four base benchmarks.
- Primary references and code revisions: course repo at release `v1.1.0`
  (this fork, current `main`); session report
  `reservoir-dynamics-report-2026-11-27.md` (evidence-graded: measured
  gradient behavior, reasoned timescale design); `att_res` code at
  `~/Projects/screening/att_res/` (AERC implementation; the `no_grad` scan
  finding and depth measurements were executed there). The idea is the
  student's own; no external paper's effect size is claimed for this task.
- Known risks or uncertainties:
  - Expected effect size is small (order 0.01 nat) and the run-to-run noise
    floor for this recipe is unmeasured (the repository contains one 3B run),
    so the inconclusiveness bar may dominate; three seeds are out of budget
    unless the professor grants more allocation.
  - Hardware mismatch (RX 6600 XT 8 GB vs the documented RTX 3090 24 GB):
    timing comparisons with supplied numbers are invalid; equal-token
    comparison is still well-defined, but VRAM capacity must be confirmed —
    microbatch size may need reduction (token accounting is unaffected).
  - Reservoir states are window-boundary dependent (h₀ = 0 per 2048 tokens);
    τ is therefore kept ≤ 500 — longer time constants would mostly encode
    position-in-window.
  - Determinism/resume: the bank must be built from a dedicated seeded
    generator and registered as buffers, or a resume at update 1,000 silently
    changes features and breaks resume-equivalence and fingerprint checks.
  - The scored path is untouched: states depend on `input_ids` only and enter
    below `final_norm`; no benchmark adapter, no change to scoring, targets,
    alignment, normalization, tokenizer, or validation bytes.
  - The idea competes with a fully learned token path that already has
    2048-token attention in 6 of 18 layers; a null result is realistic.

## Implementation status (2026-11-27, code landed, no run started)

Bank-construction update (2026-11-28): after the first nano-scale pilot arms
(commit `ef619de`), the eigenvalue-rescaled Gaussian recurrent matrices and
per-bank scalar leaks were **removed**; the Haar-orthogonal + per-neuron
log-spaced leak ladder (the `nano-oaerc` arm, final val CE 6.7719 vs 6.7768
Gaussian vs 6.8108 control at 24.9M tokens) is now the only construction, and
the `reservoir_orthogonal` / `reservoir_log_leaks` config fields are gone.
Caveat recorded: the Gaussian-vs-OAERC gap (0.005 nat) is single-seed and within
pilot noise, so this is a simplification decision (one defensible construction),
not an evidence-ranked superiority claim; the historical Gaussian run is kept in
`scaling/runs/nano`.

Implemented and CPU-verified in this working copy:

- `reservoir.py` — `FrozenReservoirBank`: 4 leaky tanh reservoirs
  (α = 1.0/0.5/0.25/0.15, ρ = 0.95/0.967/0.98/0.987 → τ ≈ 20/61/200/513),
  dedicated-generator deterministic construction (seeded by
  `reservoir_seed`, default 1337), int8 ±1 token expansion, FP32 scan with
  autocast disabled, spectral radius set by eigenvalue rescaling, and an
  in-place carried state for chunked generation (CUDA-graph-safe reset).
- `model.py` — config fields (off by default: baseline checkpoints and the
  default recipe are untouched), the third PLE term in `_build_ple`
  (zero-initialized projection below `final_norm`), total/frozen parameter
  counters, and the reservoir-carry reset hook.
- `train.py` — `--reservoir` flag, resume mismatch guard
  (keep `--reservoir` unchanged when resuming), and frozen/total/timescale
  logging. `scripts/train.sh` gains `RESERVOIR=1`; default invocation is
  byte-identical to before.
- `inference.py` — `KVGenerator.generate` resets the carried state per
  sequence. The scored paths need no adapter: validation and the benchmark
  harness (`scripts/evaluate.py`) call the fresh-window `_decoder`.

Verified (executed): baseline trainable count is still exactly 146,496,016;
candidate counts match the table above; projection lands in the Muon group and
the norm in the auxiliary AdamW group while the frozen bank is excluded from
the optimizer; `tests/test_reservoir.py` (10 checks: causality, per-row
independence, chunk/carry equivalence, deterministic + seed-sensitive
construction, spectral radii, parameter accounting, gradient routing,
zero-init functional equality with the baseline, config JSON round-trip
including pre-change checkpoints); full CPU test suite, `check_starter.py`,
and `verify_artifacts.py --checkpoints none` all pass.

Candidate commands (after the CPU probe and pilot gates):

```bash
# candidate arm
RESERVOIR=1 OUT_DIR=runs/reservoir_ple_3b GPU_ID=0 bash scripts/train.sh
# ablation arm (fixed random projection, no recurrence): not yet implemented
```

Not yet implemented: the no-recurrence ablation arm, the CPU falsification
probe, and the frequency-conditioning option (folded in as one factor only if
the state-variance audit motivates it).

## Experiment ledger

| Run | Change / hypothesis | Seed | Tokens | GPU-hours | Result / status | Next decision |
|---|---|---:|---:|---:|---|---|
| CPU probe | do reservoir states add predictive power over K-gram context? | n/a | ~50M (probe) | 0 (CPU) | not started | pass → pilot; fail → stop, negative report |
| data check | verify all four training-stream SHA256s vs `baselines/3b/data.sha256` | n/a | n/a | 0 | not started | verify → supplied control is free; else run own control |
| pilot | + frozen bank + projection, truncated run | 1337 | ~150M | TBD (measure) | not started | pre-registered rule vs matched control |
| control | supplied baseline (unchanged) | 1337 | 3B | 0 if hashes verify | not started | candidate vs control final CE |
| candidate | + frozen bank + projection, full budget | 1337 | 3B | TBD (measure) | not started | final CE vs 3.0082439556717873 |
| ablation | random projection, no recurrence, same cost | 1337 | 3B | TBD (measure) | not started | isolates the temporal mechanism |

## Open question for the professor

Is the allocation one full run or more (candidate + ablation)? With one run
only, the honest deliverable is a preliminary A-track result plus the
mechanism ablation.
