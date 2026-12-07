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

## 2026-12-02 — 3090 rental spec written (`docs/VAST_3090.md`)

**No GPU was used and no run was started in this entry.**

**What changed.** New `docs/VAST_3090.md`: the settings needed to rent a
single RTX 3090 on vast.ai, derived from the repo's own install and launch
requirements, plus the per-phase launch shapes for P0–P4 and the recording
rules that apply on a rented host. `STATUS.md` points at it from the
situation, the next-step list and the card-access bullet.

**Sources used, not re-measured.** `README.md` (one 3090, 24 GB);
`scripts/install.sh` (Linux x86_64, Python 3.12 asserted, `torch==2.8.0`
cu128, flash-attn `2.8.3.post1` cp312/cxx11abiTRUE wheel, liger 0.8.4,
einops 0.8.2); `requirements.txt` (`datasets==5.0.1`); `docs/SETUP.md` §1–§4
(disk guidance, toolkit fallback for building flash-attn, preparation order);
`scripts/train.sh` (GPU-UUID pinning, wait-while-busy, 4 OMP / 4 compile
threads, `--compile-mode max-autotune-no-cudagraphs`, micro-batch 20 ×
accum 4); `docs/BASELINE.md` (38103.960 s reference wall time, 14413.765 s
preparation); `docs/PROTOCOL.md` (uninterrupted-run preference, the
must-record list); `docs/OPTIMIZATION_3090.md` §4 (phase gates).

**Reasoning and limits.** The rental fields are inferences from those
requirements: driver ≥ 570.26 preferred and ≥ 525.60.13 as the
minor-version-compatibility floor, ≥ 60 GB disk, ≥ 32 GB RAM, ≥ 8 vCPU, and
on-demand rather than bid. They are labelled *(extrapolated)* in the document
because no repo file states them and no instance has been tested. The 12 h
duration floor comes from the reference 10.6 h run plus the fact that P0–P4
need same-session matched pairs, so splitting them across two rentals
invalidates the throughput comparison. Two gaps remain open: P2's forward-only
probe harness still has to be written (the backend is per-call;
`SCREENING_CORE_BACKEND` switches forward and backward together), and the
rental does not imply any 3B allocation — P5 still requires the professor's
approval.

## 2026-12-02 — Custom vast.ai template scaffolding (`scripts/vast_*.sh`)

**No GPU, no rental, no instance and no template were created in this entry.**

**What changed.** Two new scripts, both covered by
`scripts/check_starter.py`'s `bash -n` sweep (they live flat in `scripts/`,
like the existing launchers):

- `scripts/vast_template.sh` — prints, or with `--apply` creates, a vast
  template that pins the settings derived in `docs/VAST_3090.md`: image
  `vastai/base-image:cuda-12.8.1-cudnn-devel-ubuntu24.04-py312-2026-11-20`
  (CUDA 12.8 devel + cuDNN + Python 3.12 + `/venv/main`, layers that vast
  hosts already cache), SSH + `--direct`, 80 GB disk, and the offer filter
  `gpu_name=RTX_3090 num_gpus=1 gpu_ram>=23 cpu_ram>=32 cpu_cores>=8
  disk_space>=60 cuda_vers>=12.8 inet_down>=100 duration>=2 rentable=True
  rented=False reliability>=0.98 verified=True`. Dry run is the default; it
  never rents.
- `scripts/vast_provision.sh` — idempotent first-boot provisioning: clone (or
  reuse) the repo, select a Python 3.12 interpreter (`/venv/main/bin/python`,
  then `python3.12`, then `apt-get install`), run the repo's own
  `scripts/install.sh`, then `check_starter.py`, `verify_artifacts.py
  --checkpoints none` and the CPU unit tests, and report
  torch/CUDA/GPU/BF16. `PREPARE_DATA=1` opts into corpus preparation; it never
  trains.

**Vendor facts checked, not assumed.** The template CLI field list and the
offer-filter field/operator syntax come from
`docs.vast.ai/cli/reference/create-template.md` and
`docs.vast.ai/cli/reference/search-offers.md` (fields `cuda_vers`,
`duration`, `rentable`, `rented`, `verified`, `reliability`, `cpu_ram`,
`cpu_cores`, `disk_space`, `gpu_ram`, `gpu_name=RTX_3090`). The base image's
Python-per-tag mapping, `PROVISIONING_SCRIPT`/`PROVISIONING_MANIFEST` boot
hooks, `/venv/main`, the `user` UID 1001 account and the layer-caching
rationale come from the `vast-ai/base-image` README. Both image tags
(`…-py312` and `…-py312-2026-11-20`) were confirmed present on Docker Hub via
its tags API, so the pinned date is real rather than invented.

**Verification actually performed.** `bash -n` on both scripts;
`python3 scripts/check_starter.py` passes (20 Python files + shell syntax,
including the two new scripts); `scripts/vast_template.sh` dry run prints the
expected command and rejects a non-https provisioning URL with exit 2; and
`scripts/vast_provision.sh` was exercised end-to-end on this desktop against a
throwaway clone with a stub `.venv` and `PYTHON_BIN` pointing at the local
3.12 interpreter — it walked repo-detect → interpreter-select → venv-skip →
`check_starter.py` PASS → `verify_artifacts.py` PASS → non-fatal version report,
and exited 1 with `FAILED: CPU tests failed` when the tests were forced to run
without torch (correct failure propagation).

That test found a real bug, now fixed: the post-install checks and unit tests
were being run with the *base-image* interpreter instead of `.venv/bin/python`,
so on a real host the tests would have failed on missing torch even after a
successful install. The script now asserts `.venv/bin/python` exists and uses
it for every post-install step; the version report is deliberately non-fatal.

**Limits.** Nothing here has run on a real instance: the image tag, the search
filter and the `PROVISIONING_SCRIPT` URL flow are vendor-documented but
unproven for us, and the provisioning path additionally requires a publicly
fetchable copy of the script (mode B in the doc avoids publishing anything).
Template creation is an account side effect and needs
`--apply` plus `vastai set api-key`; no key is stored in the repo. Still no 3B
allocation: P5 is unchanged.

### 2026-12-02 — correction: console field mapping, and boot mode B was wrong

Checking the console flow against `docs.vast.ai/guides/templates/template-settings.md`
exposed an error in the text added above: it told the reader to clone upstream
`v1.1.0` and then run `scripts/vast_provision.sh` from that checkout, but those
scripts are new and uncommitted here, so upstream does not contain them. The
section now lists four accurate modes — platform `PROVISIONING_SCRIPT` URL,
`scp` one script and run it (works with an uncommitted tree), On-start Script
two-liner (needs a pushed branch), and manual clone (needs a ref that has the
scripts) — and adds the console field mapping (`Image Path:Tag`, `Docker
Options` accepting only ports/env vars, `Environment Variables`, `Select Launch
Mode`, `On-start Script`, `Extra Filters`, `Disk Space`) plus why "Interactive
shell server, SSH" is the right launch mode and "docker ENTRYPOINT" is not.

## 2026-12-02 — P2/P3 equivalence harness (`scripts/probe_screening_core.py`)

**No GPU was used.** This closes the gap the previous entry listed as open:
the forward-only probe harness the plan's P2/P3 gates need.

**What it does.** Compares two backends of `screening_fused.screening_core` on
identical inputs and applies the plan's gates: relative max absolute error of
`A` (≤ 1e-5), per-input gradient relative error for dq/dk/dv/dr/dw (≤ 1e-4),
a bitwise-identical repeat run (determinism), and a threshold-flip count.
`--backend triton` is the real probe (CUDA only); `--self-check` compares the
autograd Function against the materialized eager core on CPU, which validates
the harness itself. Exit codes: 0 pass, 1 environment, 3 investigate (flips),
4 gate missed. Records are JSON, so a probe lands directly in
`scaling/runs/timing/<name>/probe.json`. Tolerances are overridable
(`--forward-tol`, `--backward-tol`) for investigation runs.

**CPU measurements (this desktop, torch 2.14.1+cpu, seed 1337).**
Self-check at the default shape (b1 h2 t512 dk16 dv64): forward relative
error **1.02e-07**, worst gradient **5.5e-07**, `STATUS: pass`. Self-check at
the full preset core shape (b1 h8 t2048 dk16 dv64): forward **1.03e-07**,
worst gradient **2.96e-07** (dw), `STATUS: pass` — so the tiled reference and
the autograd Function agree to ~1e-7 at the shape the 3090 session will use.

**Flip proxy, and why it is only a bound.** The kernel keeps `c` in registers
and exports nothing, so the harness recomputes `sim` twice from the reference
formula — FP32, and with both operands' mantissas rounded to 10 bits (TF32) —
and counts sign changes of `c = 1 − r(1 − sim)`. At the full preset that gives
**339 flips overall, 75 in-band, of 12.19 M in-band positions**. That is the
FP32 → TF32 sensitivity, not the P2 number: the real P2 comparison is TF32
Triton vs TF32 eager (`float32_matmul_precision("high")` is already set on
Ampere), so its flip count should be much smaller. The plan's "expected 0"
applies to that comparison; the proxy bounds what precision alone can move.

**Verification performed.** `python3 scripts/check_starter.py` passes with the
new script; `--self-check` passes at both shapes (above); `--backend triton
--device cpu` exits 1 with `RuntimeError: triton screening backend requires
CUDA and the triton package` and writes that into the JSON record; and a
deliberately impossible `--forward-tol 1e-9` run exits 4 with
`STATUS: gate_failed`, exercising the failure path.

**Limits.** The Triton branch, the CUDA device path and the real flip count are
all unexecuted — they are the point of the rented session. The runbook for that
session (P0 → P1 → P2/P3 → P4, with the 439 MB pilot stream that `/data/`
gitignores) is `docs/VAST_3090.md` §8.

## 2026-12-02 — Start-state capture and run harvesting

**No GPU was used.** Prepares the artifact side of the rented session: keeping
the start state, watching the run, and getting everything off the card.

**`train.py`: `init.pt` before the first update.** `save_checkpoint` already
stored a complete resumable payload (model, optimizer, grad scaler, per-loader
data position and RNG, `args`, `schedule`, `model_config`, torch/numpy/python/
CUDA RNG), but only at 1,000-update intervals, at the two branch points and at
the end — never at step 0. The run now writes `init.pt` with step `-1`
immediately after the `start` record and only when `start_step == 0`, so a
resumed run cannot overwrite a genuine start state, and resuming *from*
`init.pt` replays the run from its own beginning. It also logs an
`init_checkpoint` event into `metrics.jsonl`.

**`scripts/harvest_run.sh`.** One command pulls a run off the instance:
`rsync` of the run directory (excluding the live `job.lock`), the remote
environment record into `_host/` (GPU UUID/driver/clocks/power, compute
processes, `uname`, `nproc`, `df`, repo revision and dirty state,
`pip freeze`, torch/CUDA/FlashAttention versions — the `docs/PROTOCOL.md`
list), and `manifest.json` with SHA256, bytes and mtime per file plus a
first/last train-loss and first/final validation-loss summary read from
`metrics.jsonl`. `VERIFY_PT=1` loads each checkpoint locally and prints step,
parameter count and payload keys. `/artifacts/` was added to `.gitignore` so
weights cannot drift into a commit.

**Verification performed (CPU only).** A throwaway script built a tiny
`MiniPLE`, saved through `train.save_checkpoint` at step `-1`, reloaded it and
asserted every expected payload key, `step == -1`, the stored `model_config`,
key-for-key agreement of the state dict and bitwise-equal weights after a
round-trip. `harvest_run.sh` was then run end-to-end against a fake run
directory: rsync, 5-file manifest with per-file SHA256, the summary correctly
reported `last_train` 9.98 / `final_validation` 9.51 at 3,276,800 tokens and
18,310 scheduled steps, and `VERIFY_PT=1` reported `step=-1 params=4,908` with
the full key list. `bash -n` and `scripts/check_starter.py` pass.

**Pre-existing environment gap, not a regression.** `python3 -m unittest
discover -s tests` here runs 61 tests with one module-level `ImportError`
(`No module named 'tokenizers'` in `tests/test_prepare_data.py`): this desktop's
system interpreter lacks the pinned `datasets`/`tokenizers` deps that
`scripts/install.sh` provides on a target machine. Nothing in this entry touches
that path.

**Limits.** The `main()` wiring of `init.pt` needs a GPU plus prepared data, so
it is unexecuted; the harvest script's remote branch (ssh env capture) is
unexecuted too. Both are first checks of the rented session.

**Disclosure.** `train.py` now differs from the revision the 3B control ran
(`ab78ea3`); the diff is commit `3c3a26c`, and editing the trainer is explicitly
allowed by `docs/SETUP.md:119` and `AGENTS.md:28` (and required by
`docs/PROTOCOL.md:48` for tracks that need a different save policy). The change
adds a checkpoint write and a log line; it does not alter the model, the
schedule, the data order, the loss, the normalization or the optimizer, so no
score changes. Two consequences to state anyway: (1) any run from this revision
is a software difference versus the supplied control; (2) for a Track-C time
comparison the `init.pt` write sits inside the timed region, so the matched
reference must carry the same save policy or the delta must be disclosed
(`docs/PROTOCOL.md:48`).

## 2026-12-02 — First rental: instance up, sshd dead, no session

**No GPU work was done.** Instance `63703410` (`58.243.208.64`) was rented from
the custom template (image `vastai/base-image:cuda-12.8.1-cudnn-devel-
ubuntu24.04-py312-2026-11-20`, SSH mode, disk 60 GB) and came up with a
container whose supervisor stack was healthy but whose SSH daemon never
listened. The session therefore did not start: nothing was installed, no data
was transferred and no probe ran.

**What was measured.** The instance card's external mappings, probed directly:

| External port → container | Result |
|---|---|
| 42107 → 22 (ssh) | refused, ~280 ms |
| 42028 → 1111 (portal) | open |
| 42081 → 6006 (Tensorboard) | open |
| 42069 → 8384 (Syncthing) | open |
| 42149 → 8080 (Jupyter) | refused (expected under `--ssh`) |
| 42093 → 10100, 42015 → 10200 | refused |

`ping` to the host succeeded (260 ms RTT, no loss) and
`curl -sSI http://58.243.208.64:42028/` returned `HTTP/1.1 401` from Caddy with
Basic auth. So the machine is alive, the container booted, the base image's
supervisor services are running, and only vast's SSH setup is missing. This is
not a key, firewall or template-syntax failure.

**One diagnostic error, recorded so it is not repeated.** The first probes hit
`1111` and `8080` *on the host* and reported "everything refused", which looked
like a dead instance. Those are container-side numbers; the reachable ports are
the ones in the card's mapping list. The check that resolved it was probing the
external ports listed by vast.

**Key check (inconclusive by design).** `~/.ssh/id_ed25519` exists, is
passphrase-free (usable under `BatchMode`) and authenticates to GitHub as
`FreshMedlar`, so the pair is valid; `id_rsa` is also present. Whether it is
registered in the vast account could not be tested because SSH never reached
the auth phase. Registration is a prerequisite the student confirmed by hand.

**Decision.** Fix order, in `docs/VAST_3090.md` §10: restart once (the SSH setup
races the base-image `entrypoint.sh` onstart); if port 22 is still refused,
recreate with Launch mode "Jupyter-python notebook + SSH" on the same image tag;
if that also fails, take a different host. Stop rather than leave running while
waiting, since an idle 3090 with no shell produces nothing.

**Still unverified on hardware** (unchanged by this attempt): the provisioning
script on a real instance, the remote env capture in `harvest_run.sh`, the
`init.pt` write inside `train.py`'s `main()`, and the Triton branch of
`scripts/probe_screening_core.py`.

## 2026-12-02 — Second rental (instance `63706103`): fused core verified on GPU, nano screening trains stably

**Scope set by the student before the session:** run the *nano* screening
model with the single optimization intended for the final big training — the
fused Triton screening core — as a stability check and a rehearsal for the
next rental. No full-preset ladder, no loss claims, no reservoir work. The
objective was operations as much as science: learn what the next vast.ai
instance needs so it loses no time.

**Provisioning (first real `vast_provision.sh` run).** Instance `63706103`
(RTX 3090, 80 vCPU, 60 GB overlay; launch mode Jupyter+SSH — the mode that
worked; the first rental's SSH-only mode never produced an sshd). Clone plus
pinned install finished in ~12 min and the reference checks passed, but the
CPU-test gate failed: 3 failures in `test_reservoir` on the box's
torch 2.8.0+cu128 (they pass on the local 2.14.1+cpu). Reservoir is the
inactive candidate, so per the student's instruction the failures were
recorded as an environment note and not debugged; all 29 screening/fused
tests pass on the box. Tooling gap found: `vast_provision.sh:93` pipes the
unittest output through `tail -5`, so failure details never reach
`provision.log` — rerun `python -m unittest discover -s tests` directly.

**Environment pin.** Before preparing data, the venv was pinned to the
recorded preparation versions (numpy 2.2.6, tokenizers 0.23.2, pyarrow 24.0.0,
fsspec 2026.4.0; datasets 5.0.1, torch 2.8.0+cu128), matching
`data/ultrafineweb_pilot/metadata.json`.

**Data: the rebuild-on-box route, executed and measured.** The pilot stream
was rebuilt *on the instance* over its own internet (§7b recipe, seed 1337,
pinned revisions): ~600k tokens/s, ~15 min wall including downloads — vs
8114 s in the reference record. SHA256 against the student's local stream:
`stage1_l2.bin` and `val_l2.bin` verified **equal before the run launched**;
after the run, `decay_l2.bin` and `decay_l3_qa.bin` also verified equal.
`decay_l3_style.bin` was 0 bytes when the session ended: the L3 parquet
fetches hit repeated `SSL: UNEXPECTED_EOF` retries on the box's egress, and
the final relaunch died mid-flight. The nano run consumed only
`stage1_l2.bin` plus the frozen validation stream, both hash-verified, so
the comparability contract held for everything it touched. The upload route
stayed dead (~20 KB/s measured earlier the same day); the rebuild route is
the confirmed default. Next instance: budget retries for the two L3 files
and re-check their hashes specifically.

**Kernel bug, found by the first GPU compile (commit `5854fcf`).** The Triton
branch of the fused core had never executed anywhere; its first compilation
failed with `NameError('R is not defined')`: the dkv backward kernel loads
the forward `r`/`w` values but its signature and launch site never declared
or passed them. Two-line fix (declare `R, W` after `DV_`, pass `r, w` after
`dv3`), pushed to `main` and pulled on the box; local `test_screening_fused`
(18 tests) still passes. The forward and dq kernels were already consistent.

**P2/P3 equivalence** (records in `scaling/runs/timing/full-screening-p2p3/`;
box logs in `artifacts/box-logs-2026-12-02/`, gitignored):

| Comparison | Forward rel | Backward worst | Determinism | Verdict |
|---|---|---|---|---|
| TF32 vs TF32 (both arms as trained; b1 h8 t2048) | 5.05e-3 | 8.63e-3 | bitwise ✓ | gates (1e-5 / 1e-4) missed |
| true FP32 both sides (`_dot_precision` → ieee, matmul "highest") | **1.55e-7** | **5.43e-7** | bitwise ✓ | **all gates pass** |

The TF32 run's proxy flip count was 339 all-positions / 75 in-band of
12,194,304 — exactly the plan's predicted FP32→TF32 bound. The true-FP32
diagnostic isolates the cause: the kernels are **mathematically correct**;
the TF32 "failure" is the comparison floor between two valid TF32
implementations with different rounding orders, not a bug. Two harness
notes: the probe's `--precision` flag switches only the *flip proxy*, not the
comparison (measured: identical errors under both settings), and the gates
as written only bind in a like-for-like precision comparison. **Open
disclosure item for the big run:** the fused core deviates from eager at the
TF32 noise scale (~1e-3 per op); state this in the P5 ask and the report.

**The nano stability run** (harvested to `artifacts/nano-screening-fused-3090/`
with manifest and host record — the first real `harvest_run.sh` remote run,
which worked first try):

```
SCREENING_CORE_BACKEND=triton python scaling/train_scaled.py --size nano \
  --screening --screening-fused --compile off \
  --out-dir scaling/runs/nano-screening-fused-3090
```

| Metric | Value |
|---|---|
| Steps / tokens | 152 / 152, 24,903,680 (full nano budget) |
| Wall time | 499.8 s |
| Steady throughput | 54,026 tok/s |
| Peak VRAM | 2.235 GiB |
| Final train loss / val CE | 6.7806 / 6.7573 (curve 10.174 → 6.757, no NaN) |
| Params | 7,387,608 total (7,244,248 trainable, 143,360 frozen) |

Stability verdict for the big run: the fused Triton core compiles, trains a
full 24.9M-token nano budget without NaN/OOM, and its records and
checkpoints complete cleanly. **This is not a single-factor loss
comparison**: the vehicle's default reservoir bank was enabled (archived
later the same day — see below), the shape was micro-batch 16 × accum 5 on
an RTX 3090 / torch 2.8.0+cu128, while the 2026-11-28 eager `nano-screening`
arm ran reservoir-off at mb8 × accum 10 on the 6600 XT / ROCm (24,852 tok/s,
val CE 6.8373). Its loss is context, not a claim.

**Repository order (student-authorized).** Inactive candidates moved to the
branch `preserved-candidates` (created at `5854fcf`, keeping them exactly as
they were): `reservoir.py`, `tests/test_reservoir.py`, the frozen-reservoir
and declared-distillation proposals, and `presentation/`. Main dropped all
reservoir wiring (config fields, PLE injection, `--reservoir` /
`--no-reservoir` flags, launcher plumbing); `MiniPLEConfig.from_checkpoint`
now ignores unknown config keys so existing screening/baseline checkpoints —
whose stored configs carry the removed fields — still restore (asserted in
`test_screening`). `sampled_softmax.py` and `data_progress.py` stay: both are
course-distribution files (`source_manifest.json`) and the shipped 3B
recipe wires `--sampled-softmax pr360`. Verified after the move: 48/49
local CPU tests pass (the one error is the local pyenv python lacking
`tokenizers` — pre-existing, unrelated), `check_starter` PASS, `train.sh`
syntax OK, and the baseline model constructs at 146,496,016 parameters.
`docs/SESSION_HANDOFF.md` was deleted after its durable content (the
rebuild-on-box data route, the environment facts) was folded into
`docs/VAST_3090.md` §8/§11 and this entry.

**Ops facts for the next rental** (folded into `docs/VAST_3090.md` §11):
transient TLS resets hit github/PyPI/HF and even SSH sessions — retry loops,
long jobs via nohup with output to files; `pgrep -f` self-matches the ssh
command line; the local SSH call cap is ~300 s; the instance bills while
running and nothing survives recycle/destroy, so harvest before destroy.

## 2026-12-06 — Run monitoring: W&B mirror and a progress watchdog

Tooling session before a planned 10+ hour rented run. The question was what
exists of the three-ring monitoring plan discussed while planning that run.

| Ring | State before | State now |
|---|---|---|
| 1. durable on-box record | implemented (`metrics.jsonl`, `status`, `train.log`) | unchanged |
| 2. off-box mirror | only `scripts/harvest_run.sh`, i.e. a post-hoc rsync — nothing live | optional W&B mirror (`tracking.py`) |
| 3. progress watchdog | **absent** | `scripts/watch_run.py` |

**`tracking.py` (new).** `--wandb {off,online,offline}` in both `train.py` and
`scaling/train_scaled.py`, plus `--wandb-project` and `--wandb-run-name`;
`scripts/train.sh` forwards `WANDB` / `WANDB_PROJECT` / `WANDB_RUN_NAME`.
Default is off, so the baseline recipe and the existing arms are untouched.
Train records go out as `train/*`, validation as `val/*`, on the record's own
step; the run header travels as W&B config and non-stepped events as summary.
The run id is the run-directory name with `resume="allow"`, so `--resume`
continues one W&B run instead of creating a second.

Deliberate design point — **monitoring can never stop a result**: a missing
package, a failed `init`, or a failed upload prints one warning and training
continues on `metrics.jsonl`. Online `init` retries as offline (the box's
egress is known to reset TLS — see the 2026-12-02 entry), and a mirror that
fails five times in a row disables itself. No W&B value is an input to
training, and the JSONL record stays authoritative.

**`scripts/watch_run.py` (new).** The ring that was missing. Reads a run
directory and alerts when (a) `status` reports a trainer failure, (b) the
newest record is older than `--max-silence` (default 900 s), (c) the step did
not advance between two polls, or (d) free disk is below `--min-free-gib`.
Exit codes follow `probe_screening_core.py`: 0 healthy/complete, 1 no record
yet, 2 alert. It never touches the run, and it works on an rsynced copy. A
NaN loss cannot be observed here — `train.py` writes JSONL with
`allow_nan=False`, so a NaN kills the write first, which is exactly what the
silence check catches.

**Checked (CPU only).** `tests/test_tracking.py` (9 tests, stub `wandb`
module, no network) covers inertness when off, the missing-package path, the
online→offline fallback, prefix/step mapping, the equal-step train/validation
order, decreasing-step handling, non-numeric field filtering, and the
self-disable after five failures; it also asserts both trainers still write
the record and forward exactly that record. `tests/test_watch_run.py`
(8 tests) covers healthy, silent, stuck-step, failed-status, complete,
torn-final-line and missing-directory cases. `python3 -m unittest discover -s
tests`: 62 pass, 1 error — the pre-existing local `tokenizers` import gap.

End-to-end: `scaling/train_scaled.py` ran twice at a 1,280-token budget
(`--wandb off` vs `--wandb offline`); losses, LR and grad norms are
bit-identical and only wall-clock throughput differs, which is the intended
"mirror changes no science" property. With `wandb` absent locally the run
printed the single warning and continued. `docs/VAST_3090.md` §9 now documents
the three rings, the login step and the key-handling rule.

**Not verified.** No W&B call has run against the real service from this
machine (only stubs, plus the missing-package path), and `train.py`'s `main()`
beyond argument parsing was not executed here: its budget checks require the
prepared pilot's 180M-token mixture boundary, so a first live W&B run is a
box-side check. Both are worth a one-line confirmation at the start of the
next rental, before the long job is left unattended.

**`docs/BOX_CHECKLIST.md` (new, same day).** The once-per-instance do-list for a
rented 3090, in order, with the command and the gate for each step: what to
push and prepare on the laptop first, the rental settings, first contact,
provisioning (`vast_provision.sh` with `REPO_URL`/`REPO_REF` overrides), the
environment checks, W&B login, the pilot-stream rebuild with its four
hash gates, a two-minute smoke test that exercises the new mirror and watchdog,
the detached launch, the gates before leaving the box unattended, and the
harvest-before-destroy rule. `docs/VAST_3090.md` now links it from the top and
from §8.

Two constraints surfaced while writing it, both recorded in the checklist:

1. **`vast_provision.sh` still defaults to `REPO_REF=v1.1.0`**, which contains
   neither `tracking.py` nor `scripts/watch_run.py`. The box cannot mirror or
   be watched until a ref carrying this work is pushed and named in
   `REPO_REF`.
2. **`scaling/train_scaled.py` has no periodic checkpoint and no `--resume`**
   — `--save-weights` writes `model.pt` only after the last update. For a 10+
   hour run on that vehicle, a box death costs the whole arm and leaves only
   the curve (`metrics.jsonl`, `summary.json`, W&B). That is a real risk for
   the planned long run and is stated as such rather than glossed; adding
   periodic checkpointing plus resume equivalence is a separate, larger change
   than this tooling session.

The checklist's smoke-test command (4,096 tokens, nano, `--wandb online`) was
run locally on CPU to confirm it completes and that `scripts/watch_run.py`
reports the resulting directory healthy (`exit=0`); the W&B leg of it remains
the box-side check.

## 2026-12-06 (2) — Scaled-vehicle checkpoint/resume; provisioning now clones this repo

Two follow-ups from writing `docs/BOX_CHECKLIST.md`; both close gaps it had to
flag rather than gloss.

**Provisioning clones this repo's latest code.** `scripts/vast_provision.sh`
defaulted to `REPO_URL=spindro/miniple-challenge`, `REPO_REF=v1.1.0` — the
course release, which predates `tracking.py`, `scripts/watch_run.py`, the
`--wandb` flags and the checkpoint work below. Defaults are now
`https://github.com/FreshMedlar/miniple-challenge.git` and `REPO_REF=main`, so
a fresh instance runs the same code as this checkout. Two additions matter for
the record: an existing checkout is fast-forwarded to `REPO_REF`
(`UPDATE_REPO=1`, tag or branch) and **never** force-reset — a failed
checkout/merge is logged and the tree is left alone — and the resolved commit
SHA, branch and `describe` are logged, with a dirty-tree warning, so
`docs/PROTOCOL.md`'s "source revision" is captured at provisioning time instead
of reconstructed later. Verified against a local git fixture: a stale clone
fast-forwarded to the new commit, a tag ref checked out detached, and a dirty
checkout kept its local file with the warning emitted. `REPO_REF=v1.1.0` still
works when the course release is deliberately wanted.

**`scaling/train_scaled.py`: periodic checkpoint + resume.** `--save-weights`
used to write `model.pt` only after the final update, so a dead instance cost
the whole arm and left only the curve. Now `--checkpoint-minutes` (default 20,
`0` disables) writes `<out-dir>/latest.pt` atomically (tmp + `os.replace`) with
weights, optimizer state, both loader positions, torch/numpy/python/CUDA RNG
states, args, run header, model config and the validation curve; the end state
is always written. `--resume <path>` restores all of it — checkpointing the
state rather than the curve is the point, since Muon's momentum and the
loader's position decide whether the replay is the same trajectory.
`load_checkpoint` refuses a checkpoint it cannot replay honestly: `total_steps`,
`tokens_per_step`, `train_file_bytes`/`val_file_bytes`, and the budget,
geometry, LR pair, weight decay, clip, seed, screening flags, compile mode and
dtype are compared and a mismatch raises with the field named. A resumed run
appends a `resume` record to `metrics.jsonl` and adds `resumed_from`,
`start_step`, `timed_steps` and `checkpoint_minutes` to `summary.json`; its
`wall_seconds`/`steady_tokens_per_second` cover the resumed segment only, which
`docs/VAST_3090.md` §9 now states so a resumed speed claim is labelled.

**Checked.** `tests/test_train_scaled_resume.py` runs the property that matters
rather than the mechanics: a synthetic packed corpus, a full 60-update
reference run, a second run killed with `SIGKILL` once `latest.pt` reached step
6, and then a resume of that directory. Every per-step train loss matches the
uninterrupted reference to 9 decimals (same batches, same optimizer momentum,
same RNG), the `resume` record lands at `killed step + 1`, the final
`latest.pt` reports step 59, and the payload carries every state key. A second
case resumes with a doubled token budget and must fail with
`Resume mismatch`. Full suite: 64 pass, 1 error (the pre-existing local
`tokenizers` import gap); `check_starter.py` PASS; `bash -n` clean on both
shell scripts.

**Not verified.** Nothing here ran on a GPU: the resume equivalence is CPU
evidence, and a `torch.compile`d resume (`compile != off`) restores into the
unwrapped module, which is the same object the optimizer updates, but its
recompile cost after a resume belongs inside a resumed wall clock and has never
been measured. `--checkpoint-minutes` on a 24 GB card also interacts with
checkpoint size (~1.4 GB per `latest.pt` at the full preset), which is a disk,
not a VRAM, question — worth one observation on the next rental.

## 2026-12-06 (3) — Screening KV-cache decoding path (FP32 keys and values)

`ScreeningAttention.forward` used to raise on any cache. Implementing it was
mostly a question of what the cache has to *be*, and the answer is unusually
favourable: the learned window is a cosine that reaches exactly zero at
`d = -w`, so keys older than `w_h` contribute nothing and a dense cache with a
distance mask is the same function as the windowed training path — not an
approximation, and no ring buffer needed to be correct. That is the one place
screening beats softmax attention structurally: it has no global normalizer to
reconstruct.

**Design as built.**

| Decision | Choice | Reason |
|---|---|---|
| Stored tensors | L2-normalized **and MiPE-rotated** keys, normalized values | the score is taken after both, so caching raw projections would silently differ from training |
| Precision | FP32 keys **and** FP32 values (per instruction) | the acceptance threshold decides on the similarity; rounding a stored key flips which keys survive |
| Cache layout | `[B, H, max_seq_len, dim_keys]` + `[B, H, max_seq_len, dim_values]`, per block | per-head (no KV sharing), dense — the mask makes the extra slots free of effect |
| Allocation | `Attention.allocate_cache` → `MiniPLE.new_kv_cache(batch)`; `KVGenerator` now asks the model | the attention module owns its layout; GQA keeps `[B, seq, kv_heads, head_dim]` in the model dtype, screening keeps FP32 per-head |
| Positions | `_mipe(q, k, positions)` with `[T]` or `[B, T]` absolute positions | MiPE is absolute, so a key is rotated once at insertion; the refactor is bit-identical to the old `arange` version (asserted in a test) |
| Prefill | `T_q ≠ T_k` with an absolute offset, query blocks of 128 | `KVGenerator` prefills in 512-token chunks, so the cached path must score a query block against a growing cache, not just one token |
| Graph safety | scatter write and every mask built from index tensors; no host read of `cache_lengths` | a `.item()` in the decode step would stall and break capture; the context bound is checked from shapes here and by `KVGenerator` |

`KVGenerator` also no longer rejects a screening model over `head_dim % 16`
(that limit is FlashAttention's RoPE kernel, which screening does not use).

**Checked (CPU).** `tests/test_screening_cache.py` (9 tests): chunked prefill
equals the fresh-window forward; single-token decode equals re-running the
prefix, at every step of a 12-token sequence; truncation is exact with the
window shortened to 4 against a 24-token sequence; batched/uneven chunking;
repeat decode bit-identical; FP32 cache under a BF16 model (autocast, as in
training) within BF16 tolerance of the FP32 reference; `new_kv_cache` layout per
attention type; a short cache and a missing `cache_lengths` are refused. The
fused module gets the same guarantee: a `screening_fused` model decoding
through the cache equals its own fused fresh forward, so the fused arm's
inference numbers describe its training function. Suite: 77 tests, 1 error —
the pre-existing local `tokenizers` gap. A nano screening run still trains and
validates on CPU (val CE 10.4204 at the 320-token smoke budget).

**Cost, disclosed.** At the full preset the FP32 per-head cache is 94.4 MB per
2048-token sequence against the GQA baseline's 18.9 MB — **5×**, from 640 FP32
elements per token per layer versus 256 BF16. A decode step's attention work is
~24M MACs (18 layers × 8 heads × 2048 slots × 80) against ~304M for the weight
matmuls, so the FLOPs are not the issue; the latency risk is that this is
elementwise FP32 work with per-head small GEMMs where the baseline calls
FlashAttention's fused cached kernel in BF16. **Expect slower per-token
decoding than GQA, not faster** — the point is that benchmarks become runnable
and honest.

**Not verified.** Nothing ran on a GPU: `torch.compile(fullgraph=True)` over
the scatter write, CUDA-graph capture of the decode step, and any per-token
latency measurement are all still open, and `KVGenerator` requires CUDA plus
the pinned FlashAttention, so the 6600 XT cannot exercise it. `docs/BOX_CHECKLIST.md`
§7 now carries this as a first-GPU-run check. The dense-cache choice also
leaves a known optimisation unbuilt: per-head ring buffers would cut the cache
to ~35 MB, and they are exact for the same reason the mask is.

**Training cost: none, measured.** Every cached-path statement sits behind
`if kv_cache is not None`, so the trainer never executes it and no cache buffer
is allocated during training. The only training-path edit is `_mipe` taking an
absolute-position tensor instead of an integer `t`; benchmarked at the full
preset's shapes (T=2048, 8 heads, 16 key dims) the old and new formulas are
394.9 vs 396.7 µs on a local layer and 393.5 vs 389.8 µs on a global one — both
signs, i.e. noise — and MiPE is 0.9% of one attention layer (0.26 ms against
29 ms at B=2, T=512 on CPU). Existing arms stay comparable; nothing needs
re-running because of this change.

## 2026-12-06 (4) — Third rental (vast.ai RTX 3090, `ssh -p 10618 root@198.44.98.101`): full-scale LR answer, KV decode verified, 3B run launched

**Scope set by the student:** train the screening recipe (152,392,240 params,
3B tokens) with an optimally tuned learning rate; the GQA/standard-transformer
side is not of interest (the planned P0d-mini repeat was skipped by request).
All sweeps mirrored to W&B (student login on the box; project `miniple`).

**Environment.** Provisioning per `docs/VAST_3090.md` §8; the CPU-test gate
failed on a non-hermetic missing-wandb test on hosts with wandb installed —
fixed in commit `d4e3413` (session's push; box pulled), 87/87 pass. Pilot
stream rebuilt on-box with the pinned preparation versions; **all five SHA256s
matched for the first time** (the 2026-12-02 session ended with
`decay_l3_style.bin` incomplete). All arms below ran on the pilot stream
(200M+20M tokens), same bytes, same box, same session — matched pairs only.

**Throughput and memory (full preset, same box).**

| Arm | tok/s | Peak | Note |
|---|---|---|---|
| eager GQA (P0a) | 29,357 | 9.9 GiB | reference |
| GQA `reduce-overhead` / `max-autotune` (P0b/c) | — | — | **cudagraphs refuted on GA102**: the mark-step fix (`train_scaled.py:385`) does not save the pattern; recorded negative |
| eager screening mb1 (P1) | 5,974 | 18.97 GiB | **only fitting eager batch** |
| eager screening mb2 | OOM | — | true OOM |
| eager screening mb8 / mb4 (P1) | — | — | **invalid probes** (my token-budget error: <4 updates); disclosed, not measurements |
| fused screening mb8 (P4) | 20,987 | 2.89 GiB | **3.5× eager**; passes backward-parity and determinism gates |
| fused screening mb16 (incl. `expandable_segments`) | OOM | — | twice; mb8 is the largest fitting fused batch |
| train.py screening mini (mb20×ga4, max-autotune-no-cudagraphs) | ~34,000 | 22.7 GiB | first-ever train.py+screening+fused+compile run; sampled softmax, mix_start branch, decay full-softmax switch, init.pt write all exercised |

**Nano scale (24.9M tokens, matched pair at 27×, two seeds).** GQA
5.8829 / 5.8784 vs screening 5.9358 / 5.9377 — **GQA wins by ~0.055 at 27×,
about 25× the seed noise**. This closes the 2026-12-02 question
("screening @27× = 5.7017" on the 6600 XT): that number **did not reproduce on
the 3090** (+0.234 drift); 40-step probes transfer across platforms, long
runs do not. Nano LR probe sweep: 1×→9.047, 3×→7.400, 9×→6.671, 27×→6.436,
81×→6.390, 104×→6.389 — turnover at 81×–104× **at nano scale**.

**Full-preset LR bracket (6.55M tokens/arm, 40 updates, mb8×ga10 fused,
seed 1337) — the objective's answer.**

| LR | final val CE |
|---|---|
| 1× (6e-4) | 6.7346 |
| 3× | 6.3688 |
| 6× | 6.2116 |
| **9× (5.4e-3)** | **6.1814** |
| 12× | 6.1840 (tie) |
| 27× | 6.2566 |
| 81× | 6.2386 |
| 104× (6.25e-2) | 6.2204 |

**Optimum 9×–12×; pre-registered peak 5.4e-3 (9×).** The nano turnover
(81×–104×) does **not** transfer to the full preset, and the paper's fixed
0.0625 (≈104×) is measurably worse at this scale/budget. Continuation at 9×
to 50M tokens: final val CE **5.6650** (steady 20.5k tok/s; mid-run 5.80 →
5.75 → 5.72) — the bracket ranking holds at 5× the probe budget.

**KV decode probe (`scripts/kv_decode_probe.py`).** Two earlier attempts
failed on my API misuse (forward_cached returns last-position logits only)
and on inductor; the corrected probe ran both arms eager + CUDA-graph capture
under training's autocast(bf16). **Screening decode works on GPU**: graph
captured, cached-vs-fresh max abs diff **0.0**, 4.92 ms/token vs GQA
2.90 (compiled GQA leg: 1.26 ms/token); cache 188.7 MB vs 37.7 MB per
(b=2, 2048) — the predicted 5×. Negative: inductor max-autotune cannot
compile the screening cached-decode graph on this stack (Triton
CompilationError in the generated index arithmetic; one autotune choice also
exceeds GA102 shared memory, 131072 > 101376 bytes).

**Full 3B run.** The full `data/ultrafineweb_3b` stream was **not** on the
box (only mini + pilot); per the runbook it must be rebuilt on-box (reference
record: 2.25 h). Launched detached with retry budget; a gate holds the run
until `--validate-data-only` and **all four training-stream SHA256s** pass,
then auto-launches the pre-registered configuration chosen by the student
(fast arm): `train.py --data-dir data/ultrafineweb_3b --out-dir
runs/screening_3b_lr9x --lr 5.4e-3 --screening --screening-fused --attn flash
--loss-backend liger --dtype bf16 --compile --compile-mode
max-autotune-no-cudagraphs --wandb online` with canonical defaults elsewhere
(mb20×ga4 = the tuned 163,840-token batch, warmup 10M, eval every 250
updates, `latest.pt` every 1000, seed 1337). Expected wall ~25–26 h at ~34k
tok/s (the student declined the mb8-eager arm, ~40–41 h).

**Harvest.** All chain logs, arm logs, launcher scripts, probe scripts and
metrics-only run records are in `artifacts/box-logs-2026-12-06/` (121 files,
`manifest.txt` SHA256s); weights excluded. `scripts/kv_decode_probe.py` is
the committed, corrected probe.

**Not verified.** The 3B run's SHA256 gate and launch had not fired when this
entry was written; its final CE is not yet a number. The bracket tuned peak
LR on 6.55M-token probes — the 50M continuation supports transfer but only
the 3B run is the registered comparison against the frozen baseline CE
3.0082439556717873.

## 2026-12-06 (5) — The 3B screening run: gate fired, run in flight

The full-stream prep finished in **1 h 52 min** (15:41:53–17:33:58 UTC, vs the
2.25 h reference), validate-data-only passed, and **all six SHA256s matched**
`baselines/3b/data.sha256` (stage1_l2, decay_l2, decay_l3_qa, decay_l3_style,
tokenizer, val_l2) — the A/B byte-parity precondition for comparing against
the frozen baseline. The on-box gate then launched the pre-registered run at
**17:34:12 UTC**:

```
env SCREENING_CORE_BACKEND=triton python -u train.py \
  --data-dir data/ultrafineweb_3b --out-dir runs/screening_3b_lr9x \
  --lr 5.4e-3 --screening --screening-fused \
  --attn flash --loss-backend liger --dtype bf16 \
  --compile --compile-mode max-autotune-no-cudagraphs \
  --wandb online --wandb-run-name screening_3b_lr9x
```

with canonical defaults elsewhere (mb20×ga4 = 163,840 tokens/update, warmup
10M, eval every 250 updates on the frozen 128×2048 protocol, `latest.pt`
every 1000 updates, seed 1337, scratch). W&B mirrors online to the student's
instance (project `miniple`).

**Measured in flight** (3090, torch 2.8.0+cu128): throughput climbs from
~33k tok/s to a steady **~40.8k tok/s** after the first hour (autotune cache
+ page-cache warm-up), peak memory a flat **22.72 GiB**, grad norms 0.15–0.5
at the 9× peak LR (no instability — the screening-stability claim holds).
`init.pt` wrote correctly on GPU (caveat closed). ETA at 18,310 updates:
~14:00–15:00 UTC Dec 7 (~20.5 h total).

**Step-matched validation CE vs the baseline's own curve** (same steps, same
frozen protocol, same data prefix; baseline values from
`baselines/3b/metrics.jsonl`):

| Step | Tokens | Baseline | Screening @9× | Gap |
|---|---|---|---|---|
| 250 | 41M | 5.4370 | 5.9697 | +0.53 |
| 500 | 82M | 4.4070 | 5.2357 | +0.83 |
| 750 | 123M | 4.0432 | 4.5624 | +0.52 |
| 1000 | 164M | 3.8724 | 4.0873 | +0.21 |
| 1500 | 246M | 3.6908 | 3.7884 | +0.13 |
| 2000 | 328M | 3.5943 | 3.6547 | +0.06 |
| 2750 | 451M | 3.4956 | 3.5409 | +0.08 |
| 3500 | 573M | 3.4433 | 3.4774 | +0.03 |
| 4250 | 696M | 3.4020 | 3.4251 | +0.02 |
| 5000 | 819M | 3.3608 | 3.3818 | +0.02 |

The early lag is the expected WSD cost of holding 9×; the gap settled near
+0.02 CE and the stable-phase descent rates are matched. The endpoint
verdict belongs to the 900M-token cooldown (steps 12,817–18,310), not to
these mid-run numbers; a loss against 3.0082439556717873 would be a legitimate
finding (and would bound the bracket methodology: the 6.55M-token probe
optimum does not necessarily optimize the full budget).

**Handoff:** `docs/HANDOFF_2026-12-06.md` carries the run position, the
monitoring protocol, the resume command, and the standing instructions for
whoever takes the session over.

## 2026-12-07 — The 3B screening run completed: final val CE 3.0180 vs baseline 3.0082 (a narrow loss)

`runs/screening_3b_lr9x` finished all **18,310 updates = 2,999,910,400 tokens**
at **14:37:17 UTC Dec 7** (15:37:17 CET), **21 h 2 min 53 s** after the
17:34:24 UTC Dec 6 launch (18:34:24 CET) — **21.05 GPU-hours** for the main
run, with no crash and no resume. All scheduled checkpoints wrote correctly
(`init.pt`, `mix_start.pt`, `stage1_end.pt`, `final_l3_mix.pt`, `latest.pt`);
milestones hit exactly on schedule (mix switch at step 9,155/1.50B; decay +
full softmax from step 12,817/2.10B; the sampled-softmax pool grew
10,240 → 14,336 at ~step 10,510, a scheduled change identical in both arms).
Measured throughput: ~40.8k tok/s in the stable phase, easing to ~37.8k tok/s
under the full softmax in decay; peak memory 22.72 GiB (22.80 GiB from decay
on); grad norms 0.15–0.5 throughout — no instability at the 9× peak LR.

**Result (the registered A-track comparison):**

| | Final val CE @ 2,999,910,400 tokens |
|---|---|
| GQA transformer baseline (frozen reference) | **3.0082439556717873** |
| Screening @ 9× LR (this run) | **3.0180228278040886** (ppl 20.45) |
| Gap (screening − baseline) | **+0.0098** |

**The screening arm loses narrowly.** Step-matched across all 74 common evals
(same frozen 128×2048 protocol, byte-identical data, same steps):

| Step | Tokens | Baseline | Screening @9× | Gap |
|---|---|---|---|---|
| 500 | 82M | 4.4070 | 5.2357 | +0.83 |
| 2000 | 328M | 3.5943 | 3.6547 | +0.06 |
| 5000 | 819M | 3.3608 | 3.3818 | +0.02 |
| 11500 | 1884M | 3.1998 | 3.2013 | +0.0015 (min) |
| 13000 | 2130M | 3.1612 | 3.1668 | +0.006 |
| 15000 | 2458M | 3.1023 | 3.1204 | +0.018 |
| 17000 | 2785M | 3.0382 | 3.0590 | +0.021 (decay peak) |
| 18250 | 2993M | 3.0085 | 3.0192 | +0.011 |
| 18310 | 3000M | 3.0082 | 3.0180 | **+0.0098** |

Reading, honestly:

- The WSD shape behaved as predicted early (9× peak LR costs +0.83 at 82M
  tokens, converging to ~+0.006 mean through the mixed stable phase — at one
  point step-matched parity, +0.0015 at 1.88B).
- **The expected cooldown payoff did not materialize.** During decay the gap
  *widened* to ~+0.02 (the baseline descended faster: −0.1529 vs −0.1176 CE
  from step 13,000 to the end); only the final LR→0 stretch recovered about
  half of it. The pilot-stream bracket (6.55M-token arms, optimum at 9×–12×)
  did not optimize the full 3B budget — this bounds the probe methodology:
  short-probe LR optima do not necessarily transfer, consistent with the
  earlier 6600 XT drift and the nano-pair result (GQA ahead ~0.055 at 27×).
- What this does **not** show: that the screening *architecture* is worse at
  equal tokens. The arm tested is architecture + its probe-tuned schedule; a
  full-budget LR sweep for screening was not affordable on one 3090. The
  baseline ran at its canonical 1× LR (0.0006). A screening arm at a lower
  peak LR remains an open, untested variant.
- Disclosures unchanged: fused-core TF32 floor applies to every screening
  number (P2/P3 gates bind like-for-like); single seed (1337); software
  differences vs control revision `ab78ea3` as previously recorded.

**W&B continuity:** the box's flaky egress (the same transient TLS resets seen
all session) broke the W&B heartbeat mid-run; the dashboard marked the run
"crashed" server-side while the local wandb-core service stayed alive and the
transcript kept growing. At process exit the client synced the full transcript
(5 files) to the same run, restoring the complete history; `metrics.jsonl`
(local + harvested) remained the authoritative record throughout. The dark
window is visible in the run as a gap in live-update timestamps, not as
missing data.

**Harvest:** `scripts/harvest_run.sh` pulled the full run directory to
gitignored `artifacts/screening_3b_lr9x/` (weights included, ~6.4 GiB;
`manifest.json` carries SHA256/bytes/mtime for every file; `_host/` records
the GPU/driver/venv environment the numbers were produced in).

**Provenance note (checkpoint disposition, student's instruction):** after
recording how to reproduce it, `init.pt` was deleted from the box run dir.
`init.pt` is the step −1 start state (initial weights + optimizer + loader
positions + RNG states, standard checkpoint payload): `train.py` reseeds
`random`/`numpy`/`torch`/`torch.cuda` from `--seed 1337` before model
creation and writes an equivalent `init.pt` on every fresh launch of the
same command, so it carries no information a rerun cannot regenerate (its
existence is separately evidenced by the run log line and the
`init_checkpoint` metrics event). `latest.pt` (the step-18,000 rolling
checkpoint) was deleted as superseded by `final_l3_mix.pt` (step 18,310,
post-final-validation). The three checkpoints kept and harvested:
`final_l3_mix.pt`, `stage1_end.pt`, `mix_start.pt`.

**HF mirror (2026-12-07, after the run):** the student's private Hugging Face
repo `FreshMedlar/miniple-screening-3b` now carries the complete artifact set
(sizes verified against the box originals):

| File | Bytes | SHA256 |
|---|---|---|
| `checkpoints/final_l3_mix.pt` | 1,454,444,959 | `44aa853d141a4aac7ac60dd9198a8af0781c833176fcc0d015c2fad505081277` |
| `checkpoints/stage1_end.pt` | 1,454,444,395 | `0be74116775a98f3faca5af7feb994a6d940c66f532deddc5d920a38614d53df` |
| `checkpoints/mix_start.pt` | 1,454,442,613 | `99ea35c6984f2ac3ac1e11fddc9b7661561d576b91485fd1b5b0950cbd2e49b5` |
| `metrics.jsonl` | 761,504 | (matches the local authoritative copy) |
| `val_ce_vs_tokens.png` | 132,052 | `e56afaf0978d491eecb5242890c5961975c4986df60117d3bbf0cd5bbb0f190d` |

plus the model-card `README.md`. `REPORT.md` (drafted 2026-12-07) carries the
full cost attribution: the 2.0× wall time decomposes into ~1.7× algorithmic
cost (per-head FP32 screens; 5.0× KV bytes = 2.5× per-head elements × 2×
FP32 forced by threshold exactness) plus ~10–15% kernel headroom on GA102.
The box is clear to stop once the student chooses to.

**Zero-shot benchmark evaluation of the final checkpoint (2026-12-07,
evening):** the deliverables ask for full benchmark outputs alongside the CE,
so the supplied frozen harness `scripts/evaluate.py` (untouched since
`1320da7`; the same file that produced `baselines/3b/evaluation.json`) was run
on `final_l3_mix.pt` (step 18,310), zero-shot, no limit, batch 16, on the
rental 3090. The screening checkpoint loads through the harness unchanged
(`MiniPLEConfig.from_checkpoint` restores `screening_enabled`), and the
scoring path (full-vocabulary log-likelihood via the tied embedding) is
definitionally identical for both architectures. Command:

```bash
SCREENING_CORE_BACKEND=triton .venv/bin/python scripts/evaluate.py \
  --checkpoint runs/screening_3b_lr9x/final_l3_mix.pt \
  --data-dir data/ultrafineweb_3b \
  --out runs/screening_3b_lr9x/evaluation.json
```

The env var matters: `screening_fused.py` defaults to the `"torch"` tile
reference ("correct everywhere, not fast"), and a first attempt without it
ran at ~0.28 it/s (~60× slower) before being stopped and relaunched with the
Triton backend — the same numeric path the run's own validation used (the
two backends compute the same function; P2/P3 equivalence gates). A
`--limit 8` smoke verified checkpoint loading and scoring before the full
run. Environment: torch 2.8.0+cu128, tokenizers 0.23.2, datasets 5.0.1,
flash_attn 2.8.3.post1 — all identical to the baseline's recorded eval
environment (`baselines/3b/evaluation_packages.json`); disclosed deltas:
lm_eval 0.4.13 (PyPI) vs the baseline's pinned 0.4.14.dev0 snapshot (not
distributable), numpy 2.2.6 vs 2.5.3. Dataset revisions pinned identically
by the harness; `truncated_requests: 0`; identical `sample_len` per task
(10,042 / 1,838 / 2,376 / 1,172).

| Task | Metric (correct name) | Baseline | Screening @9× (this run) | Δ |
|---|---|---|---|---|
| hellaswag | acc | 0.29466 | 0.29695 | +0.0023 |
| hellaswag | acc_norm | 0.32603 | 0.32384 | −0.0022 |
| piqa | acc | 0.64853 | 0.64363 | −0.0049 |
| piqa | acc_norm | 0.62840 | 0.63711 | +0.0087 |
| arc_easy | acc | 0.54630 | 0.54419 | −0.0021 |
| arc_easy | acc_norm | 0.47601 | 0.47769 | +0.0017 |
| arc_challenge | acc | 0.21416 | 0.21587 | +0.0017 |
| arc_challenge | acc_norm | 0.26365 | 0.26621 | +0.0026 |

Reading: every Δ is within ~1 standard error (largest |z| ≈ 0.8, piqa
acc_norm), with mixed signs across the eight comparisons — the two arms are
statistically indistinguishable on downstream zero-shot multiple choice at
this scale. The +0.0098 CE gap does not surface at this coarser instrument
(expected: both arms sit in the low-absolute-accuracy regime at 152M params /
3B tokens). Scoring throughput: ≈17 batches/s through the fused core vs the
baseline's ≈50 it/s on its eval GPU — same direction as the 1.7× decode
probe, not a new measurement class. Full-precision numbers in
`evaluation.json`; wall time ≈4 min of scoring after cached dataset setup.

Decision: recorded as the secondary evidence axis; no further benchmark runs.
Mirrors: `artifacts/screening_3b_lr9x-small/evaluation/` (`evaluation.json`
SHA256 `d78ef2ca24f44841bdc4811331707d0636d13ac122723e4880ca31a05b1c7974`,
`benchmarks.log`, the aborted reference-backend console log, the limit-8
smoke) and the HF repo root (`evaluation.json`, `benchmarks.log` — same
filenames the baseline ships in `baselines/3b/`).

**Process-record completion (2026-12-07, before the stop/destroy decision):**
the last two artifacts that existed only on the box were mirrored locally so
that destroying the instance loses nothing: the raw W&B transcript
(`runs/screening_3b_lr9x/wandb/run-20261206_173422-screening_3b_lr9x/`,
10 files incl. the `.wandb` file with its `.synced` marker — the dashboard
already carries the full synced history) →
`artifacts/screening_3b_lr9x-small/wandb/` with `wandb_sha256.txt`, and the
HF upload console log (`/workspace/hf_upload.log`) →
`artifacts/box-logs-2026-12-06/hf_upload.log` (SHA256 appended to that
directory's `manifest.txt`). Everything else — checkpoints (HF repo),
metrics, evaluation outputs, all pilot/sweep logs, chain scripts, provision
and data-prep logs — was already mirrored and hash-manifested locally.

## 2026-12-07 — Context-length extrapolation probe: screening is length-robust; the baseline's NoPE globals collapse past ~4k positions

**Student-proposed hypothesis:** screening attention should hold up better
on contexts longer than the trained 2048-token window. The mechanism
supports the hypothesis: screening aggregates through learned per-head
distance windows that reach exactly zero out-of-window and a norm-capped,
unnormalized (no softmax) aggregate, so adding keys cannot dilute attention;
the baseline's global layers are NoPE *full softmax* with learned zero-value
sinks, so beyond the trained key counts their attention mass spreads over
keys they never trained on. Local layers cannot rescue the baseline: RoPE
with a 256 sliding window only ever sees trained offsets.

**Probe** (`scripts/length_extrapolation_probe.py`, new, commit `334f654` +
two launch fixes `7ee9275`/`9dc0d92`): per-position full-vocabulary CE on
identical packed-stream windows at lengths 1024/2048/4096/8192, 4 windows
per length (same starts across lengths), bins of 512 positions, bf16
autocast, CE scored exactly like the frozen harness. Both arms built with
probe-sized buffers; screening's `window_threshold` restored to the trained
2048 (the probe's larger max_seq_len would otherwise switch MiPE on); the
baseline gets only a RoPE-cache extension (inert at positions ≤ its trained
window — locals never exceed their sliding window, globals are NoPE).
Baseline weights: the assignment's verified release checkpoint
(`scripts/download_checkpoints.py --checkpoint 3b`, SHA256-checked, 1.4 GB,
~1 min). Command on the box (3090, ~40 s of GPU):

```bash
SCREENING_CORE_BACKEND=triton .venv/bin/python scripts/length_extrapolation_probe.py \
  --arms both --out runs/length_extrapolation.json
```

**Mean CE per length** (training-stream bytes at offset 1e9 of
`stage1_l2.bin` — seen in training; diagnostic, NOT the frozen protocol;
absolute values not comparable to the val-CE score):

| Length | Screening @9× | Baseline GQA | Δ |
|---|---|---|---|
| 1024 | 3.0650 | 3.0500 | +0.0150 |
| 2048 (trained) | 2.9766 | 2.9623 | +0.0143 |
| 4096 | 3.0279 | 3.0298 | −0.0019 |
| 8192 | **3.0202** | **3.3390** | **−0.3188** |

**Per-position profile (bins of 512, averaged over 4 windows):** screening's
bins beyond the trained window wobble with content difficulty but show **no
position trend** (2.78–3.19 across all positions; its predictions at
positions 0–4095 are identical whether the window is 4096 or 8192 — pure
causality). The baseline is indistinguishable from screening up to ~4k
positions, then **accelerates monotonically**: bins at positions
4096/5120/6144/7168 average 3.15/3.40/3.50/**4.14** vs screening's
3.03/3.18/2.84/2.97. The mean-CE gap at 8192 is driven entirely by
positions > 4096 — the NoPE softmax globals diluting over untrained key
counts.

**Learned mechanism readout from the checkpoint** (144 heads): most heads
stayed local — local-layer windows median 33 tokens (min 4, max 4538);
global-layer windows median 833 (min 75, max **19,313**). **19 of 144 heads
(13%) learned windows > 2048**, concentrated in the late global layers
(median window per layer: L10 1628, L14 3258, L18 2230; layers 3–9 mostly
15–46). Global-layer acceptance thresholds reach r = 11.3 — those wide-
window heads keep only keys with cosine similarity > ~0.91, i.e. they are
selective long-range screeners, and the norm-capped aggregate keeps them
stable no matter how many keys are in window. This is the arch's dilution
immunity in one line: **non-matching keys are exactly zeroed by the
threshold, not softly downweighted by a softmax over every key.**

**Causality/consistency checks:** first-bin CE across lengths matches to
0.0001 (baseline; RoPE extension inert) and 0.004 (screening; fused-core
reduction order varies with total length — the known TF32-floor family,
disclosed). 4 windows/length → tail-bin content wobble ±0.2 per bin is
content difficulty, not position trend (screening's own flat profile
calibrates the wobble).

**Decision:** the hypothesis is supported and recorded as a secondary
finding: within the trained window the baseline still wins (+0.014 on these
bytes, consistent with the +0.0098 val-CE gap), but past the trained window
screening degrades ~nothing while the baseline collapses at far positions.
This does not change the Track-A verdict (equal-token quality at the frozen
2048 protocol); it is a separate, architecture-level property. Full JSON:
`artifacts/screening_3b_lr9x-small/evaluation/length_extrapolation.json`
(mirrored to the HF repo root); console log: `length_probe.log` alongside.
Caveats: single seed; training-distribution bytes; packed windows cross
document boundaries; the 8192 length is 4× the trained window, not "long
context" in the modern-LLM sense.

**Extension to 16k (same day, student request):** rerun with
`--lengths 1024 2048 4096 8192 16384 --out runs/length_extrapolation_16k.json`
(~90 s GPU). The 1024–8192 means and bin profiles reproduce exactly
(shared-position bin delta ≤ 0.004), so the 16k JSON supersedes the first
one. Mean CE at 16384: **screening 3.0299 (flat)** vs **baseline 4.4891** —
gap **−1.459 CE**, and the baseline's bin profile is unbounded in position:
3.12 → 3.50 (6.1k) → 4.97 (8.2k) → 5.37 → 5.73 → 6.04 → **6.24** (15.9k),
while screening stays in its content-wobble band 2.84–3.19 across all 32
bins with predictions at shared positions identical to the 8k run
(max delta 0.0037). Note the widest learned window (19,313) exceeds even
16,384, so the long-range heads are still not saturated — flatness holds
throughout their operating range. JSON mirrored locally and to the HF repo
root (`length_extrapolation_16k.json`).

**Collapse search for screening alone (same day, student request):**
screening-only, fresh disjoint-window family (offset 1.1e9 of
`stage1_l2.bin`, stride 65,536, 4 seqs) at lengths 2048/8192/16384/32768/
65536 (`runs/length_extrapolation_screening_64k.json`, ~3 min GPU). At
32,768 the context exceeds the widest learned window (19,313) for the
first time — every head's receptive field is then fully bounded. Result:
**no collapse at any length up to 65,536 = 32× the trained window.** Mean
CE 2.862 / 2.945 / 2.936 / 2.957 / 2.892 (2048→65536; the band differs
from the first family because these are different bytes — comparisons are
within-family). The 64k bin profile wobbles with content difficulty
(2.03–3.56) with **no position trend** (last bin 2.84, mid-band), and the
32k/64k profiles agree at shared positions (e.g. 16,384: 3.171/3.173;
24,576: 2.625/2.625) — predictions are stationary once windows saturate.
The only ceiling encountered is the implementation's O(T²) boolean
`local_mask` buffer (4.3 GB at 64k): `ScreeningAttention.forward` accepts
but never reads `local_mask`, so a probe-only dummy buffer would lift it
(not needed at these lengths).

**On the learned windows exceeding the trained length (reading note):**
`max_seq_len = 2048` is the training context length, the *initialization*
of global heads' windows (`init_window = max_seq_len`), and the MiPE gate
(`window_threshold`) — none of them caps the learned width. `log_window`
is a free per-head scalar under SGD; within a 2048-token window the cosine
window of a w > 2048 head never reaches zero, so "wide + flat + threshold-
selective" is an ordinary global-head function that training can and did
select (19/144 heads > 2048, max 19,313 in layer 14). The exact value
beyond 2048 is only weakly identified by training (what is identified is
the decay shape within 2048); the *function* at larger distances is
nonetheless well-defined — window decays with distance, exactly zero at
d = w — and the flat CE to 64k is its measured extrapolation behavior.

**Pre-destroy verification and final harvest (2026-12-07, ~16:40 UTC):**
before the student destroys the rental, every preserved artifact was
re-verified against the box originals and the last box-only records
pulled:

- **HF repo (`FreshMedlar/miniple-screening-3b`) vs box, file by file:**
  `checkpoints/final_l3_mix.pt`
  `44aa853d141a4aac7ac60dd9198a8af0781c833176fcc0d015c2fad505081277` ✓,
  `checkpoints/stage1_end.pt`
  `0be74116775a98f3faca5af7feb994a6d940c66f532deddc5d920a38614d53df` ✓,
  `checkpoints/mix_start.pt`
  `99ea35c6984f2ac3ac1e11fddc9b7661561d576b91485fd1b5b0950cbd2e49b5` ✓
  (LFS sha256 and sizes identical); `metrics.jsonl` box sha256
  `0d40d1ee…` = the local authoritative copy ✓ (HF copy size-identical,
  non-LFS); `evaluation.json` `d78ef2ca…` box = local ✓ (HF
  size-identical); `val_ce_vs_tokens.png` `e56afaf0…` ✓ (LFS);
  `benchmarks.log` local `8d493e00…`, HF size-identical ✓; the three
  length-extrapolation JSONs (`d0627ed1…`, `f5b66bbf…`, `61a7d184…`
  locally, HF size-identical) ✓; model-card README ✓.
- **Box checkout's uncommitted nano-pair state:** `scaling/runs/` pulled to
  `artifacts/box-scaling-runs-final/` (260 files, 3.0 MB, `*.pt` excluded —
  the nano/timing checkpoints are reproducible run outputs and were never
  preservation objects). The four nano-pair `metrics.jsonl` are
  byte-identical to the `artifacts/pilot-records/` copies already held
  locally; the four `summary.json` (~2.5 KB each) were new and are now
  preserved. Console logs `download_3b.log` and the failed-launch
  `length_probe_screening.log` added to `artifacts/box-logs-2026-12-06/`
  (manifest updated).
- **Re-obtainable by design (not mirrored):** the baseline checkpoint
  (`scripts/download_checkpoints.py --checkpoint 3b`, ~1 min,
  SHA256-verified against the bundled manifest) and the prepared corpus
  (`prepare_data.py`, hash-checked). Nothing irreplaceable remains on the
  box; the student destroys the instance in their vast.ai panel after this
  verification.

**Tracked evidence bundle for report collaborators (2026-12-07, student
decision):** the small raw records — `metrics.jsonl`,
`val_ce_vs_tokens.png`, `evaluation.json`, `benchmarks.log`, and the three
length-extrapolation JSONs (~1.2 MB total, SHA256s identical to the
verified originals) — were committed to the tracked directory
`results/screening_3b_lr9x/` (with a README) so co-authors get everything
they need from a plain `git clone`. Weights, console logs, the W&B
transcript, and pilot records remain outside git by design (HF repo +
gitignored `artifacts/`).

**Upstream merge: prepared-3B download (2026-12-07, repo maintenance):** the
instructor pushed one new commit to `upstream/main` (`99aa2da`, "Add verified
three-part download for the prepared 3B corpus"; `9d61d15..99aa2da`, new tag
`data-3b-v1`). Our `main` was 52 commits ahead on that same base, so the
merge was tested first with `git merge-tree --write-tree`, reported no
conflicts, and then merged as `586fe12`.

- **Content added:** `scripts/download_data.py` (stdlib-only installer for the
  seven prepared files: three release parts, USTAR extraction with traversal/
  duplicate/symlink rejection, per-file SHA256 against the bundled
  `baselines/3b/data_manifest.json`, disk-space and existing-data checks),
  `tests/test_download_data.py` (15 offline fixtures), `data_distribution.json`,
  `docs/DATA_ATTRIBUTION.md`, `docs/licenses/{Ultra-FineWeb-Apache-2.0,
  Ultra-FineWeb-L3-redistribution-notice,nanochat-MIT}.txt`, updated
  `source_manifest.json`, and prose updates to README/SETUP/DISTRIBUTION/
  PROTOCOL/INSTRUCTOR/VERIFICATION (data now downloaded rather than always
  reconstructed; `prepare_data.py` retained as the alternative).
- **What changed in code:** nothing behavioural. The code diffs are
  explanatory-comment removals in `model.py`, `train.py`, `prepare_data.py`,
  `sampled_softmax.py`, `tokenizer_utils.py`. No loss, validation, tokenizer,
  batching or checkpoint logic moved, and `baselines/` is untouched
  (`git diff --stat 9d61d15 99aa2da -- baselines/` is empty), so the frozen
  128×2048 protocol and the 3.0082439556717873 reference still stand
  unchanged.
- **Checked after merging (CPU only, no GPU, no network):**
  `python3 scripts/check_starter.py` PASS (25 Python files, launcher and
  guards); `python3 scripts/verify_artifacts.py --checkpoints none` PASS
  (`baselines/validation/manifest.json`, 3 files); the 15 new downloader tests
  PASS on the local pyenv Python 3.10.8 (they need no torch). The rest of the
  suite still cannot run here (no torch/tokenizers locally — unchanged
  pre-existing limitation), so the merged tree's training path is verified
  only at the starter/compile level.
- **Conflicts resolved by hand:** none required. Both AGENTS.md edits coexist
  (our session-start STATUS/EXPERIMENT_LOG rule keeps its line; the new
  downloader instructions land in "Files and implementations" and "Verify
  before spending the budget"), and the new AGENTS.md text supersedes the old
  "training data is not distributed" wording, which was true when this
  session started but no longer is.
- **Effect on our results:** none. The corpus in the recorded run was
  reconstructed with `prepare_data.py` and verified against the same canonical
  SHA256s the downloader checks, so the download route is an alternative
  provenance for identical bytes. Not re-run, and not needed for the remaining
  local coursework (`templates/result.json`, `REPORT.md`, demonstration).
