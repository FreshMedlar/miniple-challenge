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
  final frozen-protocol validation CE **3.0082439556717873** at exactly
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

## 2026-11-28 — Reference: baseline GQA tile vs the screening tile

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

## 2026-12-01 — Upstream integration: declared Gram/CKA distillation proposal merged (commit f391c4c)

**What happened (repository, not a run).** Local `main` had diverged from
`origin/main`: 9 local commits (the whole screening line of work) and 2 remote
commits from the merge base `7a2bdcd`. The remote side was
`e270faa` (adds `proposals/2026-11-30-good-view-auxiliary-objective.md`) then
`0ee7d36` (replaces that file with
`proposals/2026-11-30-declared-gram-distillation.md`); the good-view document
never existed in local history, so it is not part of this working copy.

**Decision.** Keep both histories — merge rather than rebase or discard —
because the two sides touch disjoint files and the local screening record is
already cited by `STATUS.md` and this log. A `--no-ff` merge (`f391c4c`) was
made and pushed to `origin/main` as a fast-forward (`0ee7d36..f391c4c`) on
`github.com:FreshMedlar/miniple-challenge`; `main...origin/main` is `0/0`
afterwards. Nothing was force-pushed and no local commit was rewritten.

**Checks performed.** `git merge-tree --write-tree main origin/main` returned a
tree with exit 0 (conflict-free) *before* merging, and the same for
`upstream/main`. The resulting merge changes exactly one path relative to the
pre-merge tip `bd4f706`: the added `proposals/2026-11-30-declared-gram-distillation.md`.
No existing file was modified, deleted or reordered, so no result, curve or
ledger line changed meaning. `python3 -m py_compile` passed on `screening.py`,
`model.py`, `train.py`, `scaling/train_scaled.py`, `tests/test_screening.py`.
`pytest` is **not installed** in this working copy's interpreter
(`python3` 3.10.8, no module named pytest, no repo venv), so `tests/` was not
executed; the merge touched no code, so this is a gap in tooling, not evidence
of breakage.

**Why this matters scientifically.** The merged document is a *third* Track-A
candidate and a different kind of claim from the first two: output distillation
(KL) plus linear CKA matching against the supplied 50B checkpoint. It uses a
teacher, which `docs/PROTOCOL.md` classes as a disclosed data condition rather
than an architecture-only control, so its result could not be ranked against
the reservoir or screening candidates at equal tokens. It is self-labelled
DRAFT with G0/G1 gates unmet, no GPU allocation, and no measurements from this
working copy — no number in it is verified here, and none was imported into
this log.

**Decision state (supersedes the 2026-11-28 snapshot above).** Three separate
main factors now live in the repository: reservoir (code, gates not started),
screening (code + nano pilot + LR sweep + full-budget 27× run at val CE 5.7017
vs control 6.8108), and declared distillation (proposal only). The decisive
next step is unchanged and unaffected by the merge: the **matched-LR control**
(GQA at the same 27× schedule), without which the −1.11 nats cannot be
attributed to screening rather than to the raised learning rate. Whether the
declared-distillation proposal is in scope for the authorized budget is an open
question for the student/advisor, and pursuing it requires its own gates,
budget disclosure and teacher-data labelling.

**Record fix made in the same commit.** `STATUS.md` and this log quoted the
frozen control CE as `3.0082439557317873`, and the screening proposal as
`3.008243955717873` — both typos. They now quote the canonical
**3.0082439556717873** from `baselines/3b/validation.json`. Only the documents
changed; the frozen reference and validation bytes are untouched.

## 2026-12-01 — Scope decision: screening is the only active candidate

**Decision.** Work on track A focuses solely on the screening implementation
(`--screening`, `screening.py`). `STATUS.md` now tracks that one candidate;
the other two stay documented here and in their proposals, with no further
development planned for now.

**What happens to the other two.**

- **Reservoir** (frozen OAERC banks in the PLE path, `--reservoir`,
  `proposals/2026-11-27-frozen-reservoir-ple-projection.md`): parked, not
  refuted. Code is kept and its nano arm measured 6.7719 vs control 6.8108 at
  24.9M tokens, but its planned gates (CPU falsification probe, GPU pilot,
  full run) were never started, so no claim about it is established either way.
  Reviving it means starting from gate one.
- **Declared Gram/CKA distillation**
  (`proposals/2026-11-30-declared-gram-distillation.md`): retained as a merged
  upstream proposal, not pursued. It remains self-labelled DRAFT with G0/G1
  unmet, no GPU allocation and no measurements from this working copy. It is a
  teacher-based data condition, so it was never rankable against the
  architecture candidates anyway.

**Reasoning.** Only screening has a measured, unexpectedly large signal at
nano scale (−1.11 nats at equal tokens against the base-LR control) plus a
complete implementation and test suite. Splitting effort across three candidates
would leave the decisive matched-LR control unrun for all of them. Keeping the
parked work in this log preserves the negative and unstarted results instead of
deleting them, so the choice stays reviewable.

**What this does not change.** No measurement is invalidated and nothing was
deleted or reinterpreted: the reservoir's 6.7719, the screening numbers and the
2026-12-01 merge record stand as before. The decisive next step is unchanged —
the matched-LR control (GQA at the same 27× schedule) — and raising LR 27× is a
recipe change that must be carried by the control before any result is reported.

## 2026-12-01 — Compile benchmark on the RX 6600 XT (arms 1–3)

**Setup.** Bounded timing probes of the nano screening arm (mb8×10, 163,840
tokens/step, 24 steps = 3,932,160 tokens, seed 1337, plateau LR 1.62e-2 /
Muon 2.16e-2, T=2048, validation only at the final step) to measure what
torch.compile modes buy before any custom kernel work. New `--compile {off,
default, reduce-overhead, max-autotune}` option in `scaling/train_scaled.py`
(the optimizer is built on the raw model because MuonAdamW routes parameters
by module type and name; the mode is recorded in the run header). Probe
records live under `scaling/runs/timing/` — nested one level so
`scaling/plot_runs.py` skips them.

| Arm | Result |
|---|---|
| eager (reference) | steady **20,485 tok/s**, peak **6.24 GiB**, final val CE 6.6245 |
| reduce-overhead (CUDA graphs) | **failed at the first backward**, no steps logged |
| max-autotune | **not run** — see decision |

- The reduce-overhead failure (verbatim record in
  `scaling/runs/timing/nano-screening-4m-compile-ro/launch.log`):
  `RuntimeError: accessing tensor output of CUDAGraphs that has been
  overwritten by a subsequent run`, triggered at the multiply-used
  token-embedding output across the 10-microbatch accumulation loop.
  CUDA-graph capture and replay themselves work on gfx1032/ROCm 6.4 — this is
  a trainer-pattern incompatibility, not an arch limitation. The fix named by
  PyTorch's error message is applied to the harness
  (`torch.compiler.cudagraph_mark_step_begin()` before each microbatch
  forward, gated to the cudagraph compile modes); **not yet exercised on a
  GPU** after the change.
- Decision: max-autotune not run on the 6600 XT. It contains the same
  CUDA-graph mode (the same failure was expected pre-fix), and Inductor warns
  `GPU arch does not support max_autotune_gemm mode usage` on gfx1032, so the
  extra autotuning would be largely inert here. Both arms move to the 3090
  (plan phase P0).
- Interpretation limits: tonight's eager arm (20,485 tok/s) is ~17% below the
  2026-11-28 full-budget run's 24,657 tok/s on the same config —
  cross-session throughput numbers are not comparable; the matched pair for
  any future compile claim on this GPU is tonight's eager arm.
- A CPU wiring smoke (`--compile default`, throwaway /tmp dir, 8 steps)
  validated flag parsing, the header field and optimizer/compile coexistence
  up to the compile wrap; it was killed by a 280 s shell timeout during CPU
  compilation and not re-run (the GPU probes supersede it; nothing entered
  the repo from it).

## 2026-12-01 — 3090 optimization plan and fused screening core landed (code only, no GPU)

**Plan.** `docs/OPTIMIZATION_3090.md` now contains the full design: the
evidence (T² activation arithmetic — at the full preset an eager screening
run retains ≈1.7 GB/layer × 18 layers of [B,H,T,T] FP32 activations, beyond
the 3090's 24 GB, on top of the measured −14% throughput and mb16 OOM
records; estimate to be confirmed by the P1 probe), the kernel design
(FlashAttention-style tiling **without** online statistics because the
aggregation is an unnormalized sum; exact window-band tile skipping from the
learned per-head w; tf32 dots on Ampere / ieee on RDNA2 to match each arch's
eager numerics; deterministic no-atomics backward with key-block-owned
dk/dv and torch-reduced scalar partials), phases P0–P5 with gates and
negative-result rules, binding verification/disclosure rules, and a risk
register.

**Code.**
- `screening_fused.py`: `screening_core_reference` /
  `screening_core_backward_reference` (tile-decomposed forward and
  hand-derived backward — the executable kernel spec, deterministic pure
  PyTorch), `ScreeningCoreFunction` (autograd function that saves only
  q̂/k̂/v̂ and the [H] scalars — nothing quadratic — and recomputes relevance
  tiles in backward), and Triton forward, backward-dq and backward-dkv
  kernels (written, **not yet executed on any GPU**; backend default
  "torch", Triton behind explicit opt-in).
- `model.py`: `MiniPLEConfig.screening_fused` (default False; validation
  requires screening_enabled; JSON round-trip compatible — pre-fused
  checkpoints restore to eager). `screening.py` dispatches to the fused core
  when enabled; the eager branch is byte-for-byte the same math and remains
  the reference.
- `train.py --screening-fused` with the same resume-mismatch guard as
  `--screening`; `scaling/train_scaled.py --screening-fused` (+ header field,
  `-fused` out-dir suffix).

**Verification (CPU only — no GPU was used for the fused code).** New
`tests/test_screening_fused.py` (18 tests; suite total **70 passed**):
reference forward == materialized einsum core (rtol 1e-5) including band
edge cases (w = 3, 37, beyond T); hand backward == autograd for all of
dq/dk/dv/dr/dw; fused module == eager module in forward and on every
parameter gradient; causality; learned-window reach; bitwise determinism;
config validation and round-trip; model-level zero-init equality with the
eager screening model; MuonAdamW group coverage. The tests caught a real bug
on first run — the backward accumulations were missing the `[b, h]` index and
silently broadcast across heads/batches (invisible at b=h=1, which is why
the first single-head debug case passed); fixed and re-verified. The Triton
path has **no verification yet**; plan phases P2/P3 on the 3090 are mandatory
before any number derived from it is reported.

**Decision.** Preparation for the 3090 session is complete: P0 (compile arms
with the cudagraph fix), P1 (eager-VRAM probe at the full preset), P2/P3
(Triton forward/backward equivalence), P4 (matched throughput pair). The
fused path stays opt-in and default-off everywhere until P2–P4 pass; the
eager path remains the only verified implementation.
