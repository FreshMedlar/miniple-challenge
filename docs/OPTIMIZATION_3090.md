# RTX 3090 optimization plan — the screening candidate (Track A)

Status: **PLAN + first code landed (2026-12-01). The Triton path is written but
NOT yet executed on any GPU; every number in this document that is not cited
to a run record is an estimate or a hypothesis, labelled as such.** Companion
records: `docs/EXPERIMENT_LOG.md` (2026-12-01 entries), `scaling/runs/timing/`
(probe records), `screening_fused.py` (implementation), `tests/test_screening_fused.py`
(CPU checks). The student's authorization covers bounded pilots; no full 3B run
is requested by this plan.

Goal: make the screening arm trainable at full scale on the course RTX 3090
(Ampere GA102, 24 GB, TF32 tensor cores) at a throughput that lets the
2,999,910,400-token A-metric run finish in a defensible wall time — without
changing the model's function beyond a disclosed, bounded numerical tolerance,
and without touching the frozen scoring definition.

---

## 1. Why a custom kernel (evidence)

### 1.1 Where the time and VRAM go today

`screening.py` materializes several `[B, H, T, T]` FP32 tensors per layer
(`sim`, the ReLU-squared `attn`, the `soft` window product) and keeps most of
them alive for backward. At the full run configuration (H=8, T=2048):

- one `[B, H, T, T]` FP32 tensor = B × 134 MB (B=1: 8·2048·2048·4 B);
- retained for backward per layer ≈ `sim` + `screened` + `attn` + the
  `attn·soft` product (≈3 tensors × B) plus the `[H, T, T]` `soft` window;
- at micro-batch 4 that is ≈1.7 GB **per layer**, ×18 layers ≈ **30 GB of
  saved activations — more than the 3090's 24 GB**. This is an estimate
  derived from the code; it must be confirmed with a bounded probe (P1) before
  being quoted as fact.

Consistent evidence at nano scale: the screening arm peaks at **6.24 GiB** at
mb8 (measured, `scaling/runs/timing/nano-screening-4m-eager/summary.json`),
micro-batch 16 OOMs on 8 GB, and screening runs −14% slower than the GQA
control at equal tokens (2026-11-28 record). The launch recipe for the full
run (`scripts/train.sh`) uses **micro-batch 20** for the GQA baseline — eager
screening would need ~2.7 GB per `[B,H,T,T]` tensor at that batch and cannot
run at all. So for the 3090 the fused kernel is not only a speed lever, it is
**the enabler** for the full-scale screening run.

### 1.2 What the 2026-12-01 compile benchmark on the RX 6600 XT showed

| Arm | Result |
|---|---|
| eager (matched reference) | steady **20,485 tok/s**, peak **6.24 GiB**, 24 steps × 163,840 tokens, val CE 6.6245 at 3.93M tokens |
| `--compile reduce-overhead` (CUDA graphs) | **fails at the first backward**: `RuntimeError: accessing tensor output of CUDAGraphs that has been overwritten by a subsequent run … Gradient addition node due to multiple use of tensor around: token_emb` — the multiply-used token-embedding output plus the 10-microbatch accumulation pattern overwrites graph output buffers before backward consumes them. PyTorch's error names the fix: `torch.compiler.cudagraph_mark_step_begin()` before each invocation (or clone the tensor). Graph **capture itself worked** on gfx1032/ROCm 6.4 — this is a trainer-pattern incompatibility, not an arch limit. |
| `--compile max-autotune` | **not run on the 6600 XT**: it contains the same CUDA-graph mode (same failure expected) and Inductor already warned `GPU arch does not support max_autotune_gemm mode usage` on gfx1032, so the extra autotuning would be largely inert here. It stays a 3090-side arm (P0). |

Also relevant: the historical full-budget nano screening run measured
24,657 tok/s in its session; tonight's eager arm measured 20,485 tok/s on the
same config — same-session matched pairs are the only valid throughput
comparisons; cross-session numbers only bound expectations.

`train.py` already compiles the full-run model with
`--compile-mode max-autotune-no-cudagraphs` (launcher default), i.e. the
course recipe deliberately avoids CUDA graphs; `train.py` also sets
`float32_matmul_precision("high")`, so on Ampere the eager einsums already
run in TF32.

### 1.3 Why screening is unusually fusiable

1. The aggregation `A_t = Σ_s a_ts · v̂_s` is an **unnormalized sum** — no
   softmax running max/sum rescaling, so a FlashAttention-style tiled pass
   needs no online statistics; tiles accumulate in any order.
2. Rows are fully independent; all per-head parameters (`r`, `w`, scale) are
   `[H]` tensors.
3. The learned window gives an **exact** skip: `soft = 0` for `t−s ≥ w`, so
   key tiles outside `[t−w, t]` can be skipped without approximation. Local
   heads start at w=256 against T=2048 (≈8× less quadratic work; global heads
   keep the full range). w is read in-kernel per head; no host sync.
4. `dim_keys = 16` exactly meets `tl.dot`'s minimum dimension — no padding.

### 1.4 What cannot be used

FlashAttention/SDPA/CUTLASS attention templates do not apply: threshold +
ReLU² + windowed absolute relevance is not softmax; there is no drop-in.

---

## 2. Design

### 2.1 Scope split (what is fused and what is not)

```
PyTorch (autograd, FP32, autocast disabled — unchanged)     Triton kernels
─────────────────────────────────────────────────────      ─────────────────
RMSNorm → projections (q/gates, k/v, out)                   sim = ⟨q̂_t, k̂_s⟩
l2-normalize q, k, v                                        c = 1 − r(1−sim)
MiPE rotation of q̂, k̂ (uses log_window)                     u = relu(c)²
r = exp(log_r)+1, w = exp(log_window)                      m = window(t−s, w)
                                                           A_t = Σ (u·m) v̂_s
TanhNorm(A) → gates → head scale → to_out                  (+ backward kernels)
```

Keeping the norms, MiPE and the epilogue in PyTorch keeps the kernel small,
keeps the FP32/threshold policy auditable in one place, and lets autograd
handle everything except the quadratic core. The kernel receives
already-normalized `q̂, k̂, v̂` plus `r, w` and returns the pre-TanhNorm
aggregate `A`. `screening.py`'s design constraints are preserved: the FP32
core with autocast disabled, identical train/eval function, and deterministic
evaluation (see 2.4).

### 2.2 The math (specification for the kernels)

Forward, per head h, query t, key s (all FP32):

```
sim_ts = ⟨q̂_t, k̂_s⟩
c_ts   = 1 − r_h (1 − sim_ts)                  r_h ≥ 1
u_ts   = relu(c_ts)²
m_ts   = ½ (cos(π (t−s)/w_h) + 1)  if 0 ≤ t−s < w_h, else 0
A_t    = Σ_s (u_ts m_ts) v̂_s
```

Backward, given `dA` (gradient of the TanhNorm/gate epilogue w.r.t. `A`),
per (t, s) in-band (all expressions are zero elsewhere by the same masks
autograd uses, including the ReLU subgradient at 0):

```
da_ts  = ⟨dA_t, v̂_s⟩
du_ts  = da_ts · m_ts
dv̂_s += (u_ts m_ts) · dA_t
dsim_ts = du_ts · 2 relu(c_ts) · r_h
dq̂_t  += Σ_s dsim_ts k̂_s        dk̂_s += Σ_t dsim_ts q̂_t
dr_h   = Σ du_ts · 2 relu(c_ts) · (−(1 − sim_ts))
dm_ts  = da_ts · u_ts
∂m/∂w  = ½ π (t−s) sin(π (t−s)/w) / w²   (in band, else 0)
dw_h   = Σ dm_ts · ∂m/∂w_ts
```

`dr`, `dw` are total gradients of the `[H]` tensors built outside the kernel
(`r = exp(log_r)+1`, `w = exp(log_window)`), so autograd chains them to the
parameters; w's MiPE gradient flows through the PyTorch-side rotation.

### 2.3 Precision policy

- Threshold decisions (`c > 0`) stay FP32 in registers — the docstring's
  "thresholds must not flip" constraint is preserved.
- On **Ampere (3090)** both dots use `tl.dot(..., input_precision="tf32")`:
  the eager einsums already run TF32 there (`float32_matmul_precision("high")`
  in both trainers), so this is the closest match to today's numerics, with
  FP32 accumulate.
- On **RDNA2 (6600 XT)** the kernels take `input_precision="ieee"` (no TF32 on
  this arch; matches the current eager fp32 path). Slower, but numerically
  faithful; speed on the 6600 XT is explicitly not the goal.
- Equivalence reporting (P2/P3) must state tolerance and count threshold
  flips on the probe batches; any flip is investigated, not tuned away.

### 2.4 Determinism

The screening design constraint "deterministic evaluation" rules out atomic
accumulation (run-to-run reordering). Therefore:

- `dq` is accumulated in registers per query-block program (FA-style).
- `dk`, `dv` are computed by a second kernel where each program owns a key
  block and loops its query band in a fixed order — no atomics.
- `dr`, `dw` are per-program partials written to a `[blocks, H]` buffer and
  reduced with `torch.sum` — fixed order, bitwise reproducible.

### 2.5 VRAM effect (estimate)

Saved for backward per layer becomes `q̂, k̂, v̂` (B·H·T·(16+16+64) FP32) plus
the small `[H]` scalars — O(B·T·d) instead of O(B·H·T²). The `[T,T]` window
and the quadratic intermediates are recomputed from `w` in-kernel instead of
being saved. Expected effect at the full 18-layer preset: peak activation
memory falls by roughly an order of magnitude (hypothesis; measure in P1/P4),
which is what would make micro-batch 8–20 fit on 24 GB.

### 2.6 Tiling

`BLOCK_M = BLOCK_N = 64`, `DK = 16`, `DV = 64` as constexpr. Grid
`(ceil(T/BM), B·H)`. Per query block, the key loop runs from
`align_down(max(0, m0 − w), BN)` to the block's causal end — banding is exact
because `m = 0` outside the window. Backward key-owned kernel mirrors this
over the query band `[s, s + w)`.

---

## 3. Code map

Landed 2026-12-01 (CPU-verified only — see §5):

| File | Contents |
|---|---|
| `screening_fused.py` | `screening_core_reference` (tile-decomposed forward) and `screening_core_backward_reference` (hand-derived backward) — pure PyTorch, deterministic, CPU-testable, the executable spec for the kernels; `ScreeningCoreFunction` (autograd Function, saves nothing quadratic); Triton forward, backward-dq and backward-dkv kernels with per-arch `input_precision` and no atomics; backend switch `SCREENING_CORE_BACKEND` (`torch` default / `triton` explicit). |
| `model.py` | `MiniPLEConfig.screening_fused: bool = False` (+ validation, JSON round-trip compatible); `ScreeningAttention` dispatches the fused core when enabled. |
| `train.py` | `--screening-fused` flag with the same resume-mismatch guard as `--screening`. |
| `scaling/train_scaled.py` | `--screening-fused` flag, `screening_fused` in the run header, default out-dir suffix `-fused`, and `torch.compiler.cudagraph_mark_step_begin()` before each microbatch when a cudagraph compile mode is active (the fix named by the arm-2 error; **not yet exercised on GPU**). |
| `tests/test_screening_fused.py` | CPU equivalence of fused vs eager forward and backward, causality, band boundaries (w = 3, 37, > T), determinism, config round-trip, model integration incl. zero-init equality. |

Not yet written: the KV-cache decode path (separate adapter; the benchmark
needs it regardless — `forward_cached` still raises), FP16-vs-BF16 autotuning
experiments, any CUTLASS fallback.

---

## 4. Phases and gates

Each phase is a bounded pilot; every gate is a recorded decision, and a
failed gate is a preserved negative result, not a reason to relax a check.

**P0 — 3090 baseline arms (no new code).** Re-run the three compile arms on
the 3090 via `scaling/train_scaled.py` (`off`, `reduce-overhead` with the
mark-step fix, `max-autotune`) plus the model-compile arm `train.py` already
uses. Gate: a same-session eager reference exists on the 3090 and the
cudagraph fix is confirmed or refuted there. Cost: tens of GPU-minutes.

**P1 — VRAM probe of eager screening at the full preset (3090).** A few steps
at `--size full --screening` at descending micro-batch until it fits; record
peak VRAM per micro-batch. Gate: confirms or corrects the §1.1 estimate
before any kernel work is judged against it. Cost: minutes; may OOM by design
(each OOM is data, keep the logs).

**P2 — Triton forward equivalence (3090, and optionally 6600 XT in `ieee`).**
Run `--compile off` + fused core, Triton backend, backward still eager.
Gate: `max|ΔA|/|A|` within 1e-5 on random probes and one real batch; threshold
flip count reported (expected 0 at these tolerances; any flip → investigate,
do not tune). Cost: an hour including autotune/cache warmup.

**P3 — Triton backward equivalence.** Gate: parameter grads vs the eager
path within 1e-4 relative on the probe batch; bitwise-identical repeat run
(determinism check). Negative-result rule: if the deterministic `dk/dv`
reduction costs too much speed, record the tradeoff and decide explicitly
whether atomics (nondeterminism) are acceptable — that is a disclosure
decision, not a silent change.

**P4 — Integration throughput pair (3090).** Same-session pair
`scaling/runs/timing/full-screening-*`: eager vs fused (forward+backward) at
the largest fitting micro-batch, compile time included in wall time, steady
windows as the primary metric, peak VRAM as the co-metric. Gate (hypothesis,
to be tested): fused reaches ≥1.25× steady tok/s vs eager and enables
micro-batch ≥ 8 at the full preset. If the gate fails, the negative result is
recorded and the full-run budget question is revisited with the measured
numbers; the fused path stays opt-in (`screening_fused=False` default).

**P5 — Full-run decision.** Only after P2–P4 gates pass: wire
`--screening-fused` into the `SCREENING=1` recipe discussion with the
professor, pre-register the schedule policy (the 27× plateau recipe is
already a disclosed tuning), and only then request the 3B-token allocation.

Later / optional (each with its own log entry): KV-cache decode kernel
(needed for benchmarks; also unlocks fresh-window decode speed), FP16+loss
scaling vs BF16 on GA102 (disclosed numerical change; must be decided for the
control arm question, not the screening arm alone), CUDA graphs with the
mark-step fix if P0 shows them worthwhile, CUTLASS/CUDA C++ only if Triton
falls short at P4.

---

## 5. Verification and disclosure rules (binding)

1. Matched pairs: every speed claim compares two runs from the same session
   on the same GPU state; cross-session numbers are context, not evidence.
2. Compile time is inside the measured wall time (already true in both
   trainers); steady-state windows are the primary throughput metric.
3. The fused path is opt-in and default-off; the eager path and the frozen
   evaluation bytes are untouched; the scored function changes only within
   the disclosed tolerance from §2.3, reported per P2/P3.
4. Parameter counts are unchanged by the kernel (no new parameters);
   `num_total_parameters` must stay identical between fused and eager.
5. Nothing in this plan touches validation bytes, tokenizer, causal context,
   target alignment, loss normalization, or the reference CE
   3.0082439556717873.
6. Every phase's result lands in `docs/EXPERIMENT_LOG.md` with command,
   commit, seed, tolerance, and decision — including failures.

## 6. Risk register

| Risk | Symptom | Planned response |
|---|---|---|
| Triton `ieee` dots too slow on RDNA2 | P2 slow on 6600 XT | Expected; the 6600 XT is a correctness rig, the 3090 is the target |
| TF32 flips thresholds | nonzero flip count at P2 | Investigate the boundary cases; widen FP32 for the `sim` dot only if the flips are real, and disclose |
| Deterministic `dk/dv` reduction too slow | P4 throughput below gate | Record tradeoff; explicit decision on atomics with disclosure, or keep eager backward + fused forward (hybrid) |
| VRAM still too high at mb8 | P4 peak VRAM gate fails | Banded-tile skip already helps; else reduce micro-batch and disclose the chunking change (precedent: mb8×10 vs mb16×5) |
| Autotune/compile time dominates short runs | wall time misleading vs steady | Report both; the protocol already requires including compile |
| `torch.compile` × custom Function interaction | graph breaks or recompiles | Fused path is measured with `--compile off` first; combining compile+fused is a separate arm |

## 7. Ledger plan

Probe records → `scaling/runs/timing/<name>/` (auto-skipped by the plots via
the nested directory). Phase results → `docs/EXPERIMENT_LOG.md` dated
entries + `STATUS.md` next-step updates. Full-run decision →
`templates/PROPOSAL.md`/`REPORT.md`/`result.json` when P5 is reached.
