# Experiment proposal — Multiscreen screening attention (Track-A candidate)

Status: **DRAFT / PILOT STAGE — code landed and CPU-verified, nano pilot and LR
probes executed on the local desktop GPU, no full 3B run requested or started.**

- Team / authors: FreshMedlar (student), working copy at course release `v1.1.0`.
- Primary track: **A** — lower loss at the same token budget.
- One-sentence research question: *Does replacing softmax GQA attention with
  the Multiscreen screening mechanism (bounded cosine similarity, content
  thresholding, ReLU-squared relevance, per-head learned windows) lower final
  validation CE at equal tokens, for ~+4% parameters?*
- Hypothesis and mechanism: screening gives each query *absolute* relevance
  over keys (explicit rejection of irrelevant context) instead of softmax's
  always-renormalize-everything behavior; per-head learned windows replace the
  fixed local/global split; aggressive normalization (l2norm q/k/v, TanhNorm)
  is claimed to stabilize the replacement.
- Primary metric and exact success criterion: final full-vocabulary
  next-token CE on the frozen 128×2048 validation protocol after exactly
  **2,999,910,400** predicted tokens, vs the supplied control
  **3.0082439556717873**. Success = candidate CE below control by more than
  run-to-run variability; smaller differences are inconclusive per
  `docs/TRACKS.md`. One seed is *preliminary* by rule.
- Control and treatment: control = the supplied assignment baseline (usable
  unchanged after all four training-stream SHA256s verify), or an unchanged
  control on this corpus. Treatment = identical recipe plus `--screening`
  (one main factor). Held fixed: data, tokenizer, source order, mixture, token
  accounting, seed 1337, batch, optimizer groups. The scaled-pilot control
  (`scaling/runs/nano-control`) ran at microbatch 16×5; screening arms ran at
  8×10 (equal 163,840 tokens/step; disclosed physical-chunking difference —
  which examples share a microbatch differs, see `docs/PROTOCOL.md`).
- Parameters (verified against the constructed model): baseline 146,496,016;
  screening candidate **152,392,240** (trainable = total, nothing frozen),
  inside the band 131,846,415–161,145,617 (+4.0%). Per block the GQA tile
  (qkv + out_proj + sinks + q/k norms) is replaced by q/gate, k/v, and output
  projections (dim_keys 16, dim_values 64 per head) plus three per-head learned
  scalars (acceptance width, window, head-wise output scale). The learned
  attention sinks have no screening analog and are removed — an explicit,
  reported delta.
- Starting seed or checkpoint: seed 1337, random initialization (A starts from
  scratch; no pretrained weights — the reference repos contain none).
- Data: unchanged corpus pinned by `baselines/3b/data.sha256`; frozen
  tokenizer/validation untouched; the scored path (full-vocab next-token CE)
  is unchanged — the mechanism is entirely intra-block.
- Learning-rate schedule: the baseline recipe (6e-4 AdamW / 8e-4 Muon, WSD
  70/30) is the *controlled* comparison. The nano LR probes (below) indicate
  the screening arm prefers substantially higher LR; any full run must either
  keep the baseline schedule (strict one-factor) or pre-register a tuned
  screening schedule with the tuning budget disclosed for both arms.
- GPU model/allocation: **no allocation granted for a full run.** Actual
  hardware: `medlar-desktop`, AMD Radeon RX 6600 XT 8 GB via ROCm
  (torch 2.9.1+rocm6.4) — not the documented RTX 3090; supplied timings do
  not transfer. Measured nano throughput: 24.8k tok/s screening vs 28.9k
  control; screening peak VRAM 6.17 GiB at microbatch 8 (microbatch 16 OOMs
  on this 8 GB card — attempt preserved in `scaling/runs/nano-screening-oom-mb16`).
- Correctness checks (executed, `tests/test_screening.py`, 11 checks):
  causality at module and model level, learned-window reach, per-row
  independence, deterministic construction/forward, zero-init functional
  equality with the baseline, gradient routing (all screening parameters
  receive gradients; nothing frozen), parameter accounting vs arithmetic,
  Muon/AdamW optimizer group coverage, config JSON round-trip including
  pre-screening checkpoints. Full CPU suite (52 tests) and
  `check_starter.py` pass; the default (baseline) path is byte-identical.
  Known limitation: **no KV-cache path** — chunked generation raises
  `NotImplementedError`; validation uses fresh windows, benchmarks need the
  adapter before any benchmark claim.
- Ablations planned: (1) screening at the baseline LR vs control (isolates
  the mechanism); (2) matched-LR control (same raised LR, GQA attention —
  separates "screening helps" from "this recipe was under-tuned"); (3) LR
  sweep completion. SUGAR B-SiLU is deliberately omitted (train/eval
  equivalence); it is a documented deviation from the reference, testable
  later.
- Primary references and code revisions: Nakanishi, *Screening Is Enough*,
  arXiv:2604.01178 (v3, 2026-04-01); Horuz et al., arXiv:2505.22074;
  Zhang et al., arXiv:2104.07012; ported from lucidrains/multiscreen
  commit `1ee6aa4` (v0.2.0, MIT), cross-checked against the local pure-torch
  reproduction `~/Projects/multiscreen-pytorch` commit `1dfb8f3`. Its results
  on other datasets/sizes are a hypothesis for this task, not an effect size.
- Known risks: single-seed nano evidence only; the nano pilot ended **worse**
  than control at the baseline LR (+0.027 nats) despite faster early
  convergence (−0.12 nats at ~6M tokens) — the mechanism may only pay off
  with a tuned schedule; FP32 quadratic attention costs ~14% throughput and
  limits microbatch; the interaction with the reservoir candidate is
  untested (one main factor at a time).

## Experiment ledger

| Run | Change / hypothesis | Seed | Tokens | GPU-hours | Result / status | Next decision |
|---|---|---:|---:|---:|---|---|
| nano-screening-oom-mb16 | pilot at microbatch 16 | 1337 | 0 (failed) | ~0.01 | OOM (FP32 quadratic core, 8 GB card) | relaunch at mb8/accum10 (equal tokens/step) |
| nano-screening | screening at baseline LR vs nano-control | 1337 | 24.9M | 0.28 | final val CE **6.8373** vs control 6.8108 (+0.027); −0.12 ahead at ~6M tokens; 24.8k tok/s; 6.17 GiB | LR probes — early-fast/late-plateau suggests under-tuned schedule |
| nano-screening-lr06 | 40-step probe, baseline LR 6e-4 | 1337 | 6.55M | 0.07 | val CE **9.047** | reference point for the sweep |
| nano-screening-lr18 | 40-step probe, LR 1.8e-3 (3×) | 1337 | 6.55M | 0.07 | val CE **7.243** | screen arm takes much higher LR; continue sweep |
| nano-screening-lr54 | 40-step probe, LR 5.4e-3 (9×) | 1337 | 6.55M | 0.07 | val CE **6.616** | still monotone; continue sweep |
| nano-screening-lr162 | 40-step probe, LR 1.62e-2 (27×) | 1337 | 6.55M | 0.07 | val CE **6.369**, stable (grads 0.41→0.17) | no ceiling found; run full budget at 27× |
| nano-screening-lr162-full (aborted) | full run at 27×, launched with preset mb16×5 by mistake | 1337 | 0 (killed) | ~0.003 | killed before first log point; would OOM at mb16 | relaunch at mb8/accum10 |
| nano-screening-lr162-full | screening, 27× plateau, full budget, WSD decay | 1337 | 24.9M | 0.29 | final val CE **5.7017** vs control 6.8108 (**−1.11 nats**); gap widens through decay; 24.7k tok/s; 6.17 GiB | matched-LR GQA control at the same schedule — decisive; plateau never bracketed above 27× |
| control (3B, supplied) | unchanged baseline | 1337 | 3B | 0 if hashes verify | not started | candidate vs control final CE |

Weights: `scaling/runs/nano-screening/model.pt` (gitignored; config travels
inside the checkpoint). All pilot scores are development-set, nano-scale, and
**not** comparable with the frozen 3B-token protocol numbers.
