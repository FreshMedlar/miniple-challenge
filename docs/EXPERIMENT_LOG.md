# Experiment log — MiniPLE challenge working copy

Complete, dated record of what was done, why, what was measured, and what was
decided. Companion files: `STATUS.md` (current situation, kept short) and the
per-candidate proposals under `proposals/`. Everything here is reproducible
from the cited commits and `scaling/runs/` records. All nano/pilot scores are
development-set results on the scaled-pilot corpus and are **not** comparable
with the frozen 3B-token protocol numbers.

---

## 2026-11-27/28 — Setup and baseline (commits 9d61d15, 83e7465, c5c2dc, 1320da7)

- Course release `v1.1.0`; fork-based desktop/laptop workflow documented in
  `WORKFLOW.md` (shared venv `~/Projects/.venv`; ROCm flags from `~/.bashrc`;
  training happens on `medlar-desktop`, RX 6600 XT 8 GB).
- Matched 3B assignment baseline published with canonical data hashes:
  final frozen-protocol validation CE **3.0082439557317873** at exactly
  **2,999,910,400** predicted tokens, seed 1337. This is the A-track control
  target; it may be used unchanged only after all four training-stream
  SHA256s in `baselines/3b/data.sha256` verify.
- Scaling-pilot harness added (`scaling/train_scaled.py`,
  `scaling/plot_runs.py`): nano/small/medium/large/full presets on a 200M-token
  pilot corpus, frozen validation read-only, full-vocabulary CE.

## 2026-11-27 — Candidate 1: frozen multi-timescale reservoir (proposals/2026-11-27-frozen-reservoir-ple-projection.md)

**Reasoning.** The per-token PLE lookup has no temporal context. A frozen
(random, non-trained) bank of four leaky-tanh reservoirs over the token-id
stream (τ ≈ 20/60/200/500 steps) can inject a cheap deterministic summary of
recent token history into the per-layer PLE channel space for ~0.6% extra
parameters, without touching the scored path. Design informed by the
`att_res` gradient-flow measurements (~/Projects/screening) and the
reservoir-dynamics session report of 2026-11-27.

**Implementation** (commit f65adc8): `reservoir.py` (deterministic dedicated-
generator construction, FP32 scan with autocast disabled, int8 ±1 token
expansion, chunked-carry state for generation), third PLE term in
`_build_ple` with a zero-initialized projection, `--reservoir` flag + resume
guard, frozen/total parameter counters, 10 CPU checks
(`tests/test_reservoir.py`). Default path byte-identical
(146,496,016 trainable). Candidate: 147,377,296 total (143,360 frozen),
inside the band.

**Nano pilot** (commit ef619de; 24.9M tokens, seed 1337, microbatch 16×5,
24.9M-token planned budget, RX 6600 XT):

| Arm | Final val CE | tok/s | Peak VRAM |
|---|---|---|---|
| nano-control (no reservoir) | 6.8108 | 28,851 | 5.02 GiB |
| nano (Gaussian banks, scalar leaks) | 6.7768 | 25,215 | 5.14 GiB |
| nano-oaerc (orthogonal + log-leaks) | **6.7719** | 25,161 | 5.14 GiB |

Decision (2026-11-28, commit 7a2bdcd): the Gaussian construction and per-bank
scalar leaks were **removed**; the Haar-orthogonal + log-spaced ladder
("OAERC") is the only bank. The 0.005-nat gap is single-seed and within pilot
noise, so this is recorded as a simplification decision, not a superiority
claim. Historical run data preserved in `scaling/runs/nano`.

**Still pending** (pre-registered gates before any GPU full run): CPU
falsification probe (~50M tokens, K-gram vs K-gram+reservoir probe CE),
GPU pilot ≈150M tokens vs matched control, and the no-recurrence
random-projection ablation.

## 2026-11-28 — Compliance review of the Multiscreen architecture

Reviewed `~/Projects/multiscreen` (lucidrains reference, commit `1ee6aa4`,
v0.2.0, MIT, deps einx/einops/discrete-continuous-embed-readout) and
`~/Projects/multiscreen-pytorch` (student's own pure-torch repro, commit
`1dfb8f3`) against the challenge rules. Verdict: usable as a Track-A
architecture candidate under conditions — re-implement in-repo (no new
dependencies), keep the scored path untouched, count parameters honestly,
cite paper (Nakanishi, *Screening Is Enough*, arXiv:2604.01178 v3) and exact
repo revisions, run correctness checks + pilot, and treat it as a separate
main factor from the reservoir. Paper claims on other datasets are a
hypothesis for this task, not an expected effect size.

## 2026-11-28 — Candidate 2: Multiscreen screening attention (proposals/2026-11-28-multiscreen-screening-attention.md)

**Mechanism.** Replaces softmax GQA attention: l2-normalized q/k/v; bounded
cosine similarity; content threshold `1 − r(1 − sim)` with learned per-head
acceptance width; ReLU-squared relevance; per-head learned causal cosine
window (local layers start at `local_window`, global at `max_seq_len`);
MiPE (window-adaptive rotation of the first two q/k coordinates — the
identity for global layers, preserving the baseline's NoPE design); TanhNorm
after aggregation; silu-tanh gate; learned head-wise output scale.

**Implementation** (commit 624891b): plain-torch `screening.py`, FP32 core
under BF16 autocast (threshold decisions must not flip with BF16 rounding);
`MiniPLEConfig.screening_*` fields, block selection, zero-init of `to_out`
(baseline functional equality at init), `--screening` flag in `train.py` +
`scripts/train.sh` (SCREENING=1) + scaled trainer, resume guards, and
`--save-weights` in the scaled trainer. Deviations from the reference,
documented: plain ReLU² instead of SUGAR B-SiLU (train/eval equivalence, no
straight-through estimator); MiPE windows derived from the recipe's
local/global pattern rather than a uniform init ladder; no KV-cache path
(fresh-window evaluation only — raises on cached generation).

**Checks executed.** 11 new CPU tests: module- and model-level causality,
learned-window reach, per-row independence, deterministic
construction/forward, zero-init functional equality with the baseline,
gradient routing (all screening parameters train; nothing frozen), parameter
accounting vs closed-form arithmetic, Muon/AdamW optimizer group coverage,
config JSON round-trip including pre-screening checkpoints. Full suite 52
passed; `scripts/check_starter.py` PASS; default path byte-identical
(146,496,016). Course-size candidate **152,392,240** parameters (+4.0%, in
band).

**Nano pilot** (24.9M tokens, seed 1337):

- First attempt at microbatch 16 OOM'd (FP32 quadratic similarity, 8 GB
  card); attempt preserved in `scaling/runs/nano-screening-oom-mb16`.
  Relaunched at 8×10 — equal 163,840 tokens/step; disclosed physical-chunking
  difference vs the control's 16×5.
- Result: final val CE **6.8373** vs control 6.8108 (+0.027). Curve shape:
  screening is ahead by up to −0.12 nats through ~6–10M tokens, then the
  control catches up and passes at ~13M. Throughput 24,852 tok/s (−14% vs
  control); peak VRAM 6.17 GiB; wall 1,020 s. Weights saved to
  `scaling/runs/nano-screening/model.pt` (gitignored).

**Reasoning for the LR probes.** The early-fast/late-plateau shape suggested
an under-tuned optimization scale rather than a dead mechanism: the
screening branch's activations are deliberately tiny (TanhNorm cap,
head-scale 1/√(H·L)), and with Muon's spectral update normalization the
question is empirical. References use 1e-4 (Adam, enwik8) or 1e-3 matched for
both arms — so no prior expectation of "much higher", but the pilot shape
justified probing. Probes: 40 steps, 6.55M tokens, identical geometry and
WSD schedule, only LR scaled (Muon at 4/3 of AdamW LR).

| Probe | LR (AdamW / Muon) | Final val CE (40 steps) |
|---|---|---|
| lr06 (reference) | 6e-4 / 8e-4 | 9.047 |
| lr18 | 1.8e-3 / 2.4e-3 | **7.243** |
| lr54 | 5.4e-3 / 7.2e-3 | running |

The 3× probe is dramatically better (−1.8 nats vs base at equal tokens) —
the screening arm accepts much higher learning rates. The sweep continues to
bracket the ceiling; the decisive control is the **matched-LR control**
(raised LR on GQA attention), which separates "screening helps" from "the
baseline recipe was under-tuned for this arm".

### 2026-11-28 (evening) — LR sweep completion and the full-budget high-LR run

| Probe | LR (AdamW / Muon) | Final val CE (40 steps) |
|---|---|---|
| lr06 (reference) | 6e-4 / 8e-4 | 9.047 |
| lr18 | 1.8e-3 / 2.4e-3 | 7.243 |
| lr54 | 5.4e-3 / 7.2e-3 | 6.616 |
| lr162 | 1.62e-2 / 2.16e-2 | 6.369 |

The sweep stayed monotone and stable at 27× (grad norms 0.41→0.17, no spikes)
— no ceiling found.

**Full-budget decisive run** (`nano-screening-lr162-full`; screening, 27×
plateau, standard WSD 70/30 decay to zero, mb8×10, seed 1337, 24.9M tokens,
weights saved):

- Final val CE **5.7017** vs control 6.8108 — **−1.11 nats at equal tokens**.
- The advantage survives and slightly widens through the decay phase
  (−1.03 nats at 17.7M → −1.11 at 24.9M), so at nano scale this is a lower
  plateau, not just a head start; train loss 5.76 shows no overfitting gap.
- Throughput 24,657 tok/s; peak VRAM 6.17 GiB; wall 1,024 s.
- Interpretation guard: the **matched-LR control** (GQA at the same 27×
  schedule) has not been run — until it is, the −1.11 nats cannot be
  attributed to the screening mechanism rather than to the raised schedule.
  The LR was also never bracketed above 27×.
- Operational note: the first launch of the full run mistakenly used the
  nano preset's microbatch 16×5 (known to OOM for screening); it was killed
  before its first log point and relaunched at mb8×10 — no stale metrics
  entered the record. `scaling/plots/scaling_curves.png` regenerated with all
  nine runs.

### 2026-11-28 — Reference: baseline GQA tile vs the screening tile

GQA (Grouped-Query Attention, Ainslie et al. 2023): multiple query heads share
fewer key/value heads — here 8 query heads over 2 KV heads, each KV head
broadcast to 4 query heads; 4× smaller KV projections/cache/traffic than full
MHA. Differences as implemented in this repo (`model.py` GQAAttention vs
`screening.py` ScreeningAttention):

| Aspect | Baseline (GQA) | Screening (Multiscreen) |
|---|---|---|
| Head structure | 8 query heads share 2 KV heads | one K/V head per query head (no grouping) |
| Q/K/V dims | 64/64/64 per head | 16/16/64 per head (`dim_keys=16, dim_values=64`) |
| Projections | fused qkv_proj + out_proj | to_queries_gates (q+gate) + to_keys_values (k+v) + to_out |
| Pre-norms | per-head RMSNorm on q, k | L2-norm of q, k **and v** (bounded cosine sim) |
| Relevance | softmax (weights sum to 1) | threshold `1 − r(1−sim)` then ReLU² — absolute, can be all-zero |
| Attention sinks | learned per-head softmax sink | removed (no analog) |
| Positions | RoPE local / NoPE global | MiPE rotation of first 2 q/k coords; identity for globals |
| Window | fixed hard causal 256 / full | learned per-head causal cosine soft-window |
| Aggregation | standard weighted sum | unnormalized sum of L2-normed values, TanhNorm, silu-tanh gate, learned head scale |
| Learned scalars | sink logits | acceptance width, window, head-wise scale (3/head) |
| Compute | FlashAttention/SDPA, BF16 | materialized quadratic sim, FP32 core under BF16 autocast |
| Inference | KV cache supported | not implemented (raises); fresh windows only |
| Cost | 146,496,016 params | 152,392,240 (+4.0%); ~14% slower; mb16 OOMs on 8 GB |
| Init | out_proj zero-init | to_out zero-init → baseline-equal at init |

Philosophy in one line: softmax always renormalizes (every key gets some
weight), screening rejects (irrelevant keys contribute exactly zero); and
GQA's shared-KV efficiency trick is precisely what screening gives up.

## Current decision state (2026-11-28)

- No full 3B run has been started or authorized. Any full candidate run must
  fix its schedule policy in advance: baseline schedule (strict one-factor)
  or a pre-registered tuned schedule with the tuning budget disclosed for
  both arms.
- Reservoir and screening remain separate main factors; combining them needs
  its own proposal and ablations.
- All pilot evidence is single-seed, nano-scale, development-set.
