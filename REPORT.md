# Screening attention at the 3B-token budget: a controlled negative result (Track A)

## Question and claim

**Track A — quality at equal tokens.** Starting from random initialization (seed
1337), can the **screening (Multiscreen) attention** mechanism — replacing
softmax GQA attention with bounded-cosine similarity, a learned per-head
content threshold, ReLU-squared relevance, learned distance windows, a norm
cap and an output gate (Nakanishi, *Screening Is Enough*, arXiv:2604.01178) —
reach a **lower fixed held-out next-token CE at 2,999,910,400 tokens** than the
supplied GQA transformer baseline, when trained with its probe-tuned peak LR?

**Claim the evidence supports: no.** At the full budget the screening arm
reaches final validation CE **3.0180228278040886** vs the frozen baseline's
**3.0082439556717873** — a narrow loss of **+0.0098 CE** — while costing
**2.0× the GPU-hours**. The primary target was not met. The result bounds the
probe methodology (short-run LR optima did not transfer to the full budget)
and leaves one confound open: the screening arm ran at its probe-tuned 9× peak
LR, so the architecture itself is not proven inferior — only this
architecture+schedule arm.

## Method

- **Control (supplied, not re-run):** the assignment's GQA transformer,
  146,496,016 parameters, trained on the canonical `ultrafineweb_3b` stream at
  the exact 2,999,910,400-token budget (seed 1337, BF16 + FlashAttention +
  Liger + `torch.compile` max-autotune). We use it as the unchanged control
  under the A/B precondition: our on-box data rebuild matched **all six
  SHA256s** of `baselines/3b/data.sha256` (four training streams + tokenizer +
  frozen validation) before launch. Its timing was verified from its own
  `metrics.jsonl` and `hardware.json` (RTX 3090, Ampere, driver 580.105.08).
- **Candidate:** the same 18-layer, d=640 recipe with attention swapped for
  `ScreeningAttention` (`screening.py`, ported from the lucidrains reference
  v0.2.0 and cross-checked against a local reproduction; fused Triton core
  `screening_fused.py` active, `SCREENING_CORE_BACKEND=triton`). Parameters:
  **152,392,240** (+4.0%, honestly counted: full per-head KV projections,
  gates, per-head learned windows/thresholds).
- **LR (pre-registered):** full-preset bracket on the pilot stream (1×→104×,
  6.55M tokens/arm) put the optimum at 9×–12×; peak **5.4e-3 (9×)**,
  validated by a 50M-token continuation (final pilot val CE 5.6650). The
  baseline's canonical peak is 0.0006 (1×).
- **Identical otherwise:** mb20×ga4 (163,840 tokens/update), warmup 10M
  tokens, WSD schedule (mixture switch at 1.50B tokens; decay 2.10B→end with
  full softmax; sampled-softmax pool 10,240→14,336 on schedule in both arms),
  eval every 250 updates on the frozen 128×2048 protocol, `latest.pt` every
  1000 updates, seed 1337, BF16, Liger loss, `torch.compile`
  max-autotune-no-cudagraphs.

Command (verbatim, launched 2026-12-06 18:34:24 CET by the on-box gate):

```bash
env SCREENING_CORE_BACKEND=triton python -u train.py \
  --data-dir data/ultrafineweb_3b --out-dir runs/screening_3b_lr9x \
  --lr 5.4e-3 --screening --screening-fused \
  --attn flash --loss-backend liger --dtype bf16 \
  --compile --compile-mode max-autotune-no-cudagraphs \
  --wandb online --wandb-run-name screening_3b_lr9x
```

## Reproduction

- Source revision at run start: `72d0c44` (box checkout, `main`); the only
  later commits touching the box are documentation. `train.py` differs from
  the control's `ab78ea3` by the init.pt save, one log line, and removed
  reservoir wiring — disclosed software difference.
- Environment: vast.ai RTX 3090 (GA102, 24 GB; UUID GPU-8644cf59…, driver
  595.112.07), Python 3.12.16, torch 2.8.0+cu128, CUDA 12.8; captured in
  `artifacts/screening_3b_lr9x-small/_host/environment.txt` and the W&B
  metadata. Baseline environment: `baselines/3b/hardware.json`.
- Data: `data/ultrafineweb_3b` rebuilt on-box (1 h 52 min, CPU); all six
  SHA256s match `baselines/3b/data.sha256` (recorded 2026-12-06 17:33:58 UTC).
- Correctness checks: causality/shifted targets/accumulation are exercised by
  the repo test suite (run in the box venv; `test_prepare_data` requires the
  box env — the local pyenv lacks `tokenizers`); the fused screening core is
  gated by P2/P3 forward/backward equivalence tests (like-for-like FP32,
  forward 1.55e-7 / backward 5.43e-7); cached-vs-fresh decode equivalence is
  exactly 0.0 for both arms (`scripts/kv_decode_probe.py`); `init.pt` written
  and hash-recorded; resume compatibility path present but unused (no crash,
  no resume in the final run).
- Artifacts: private HF repo `FreshMedlar/miniple-screening-3b` —
  `checkpoints/final_l3_mix.pt` (step 18,310, SHA256
  `44aa853d141a4aac7ac60dd9198a8af0781c833176fcc0d015c2fad505081277`),
  `checkpoints/stage1_end.pt` (12,817), `checkpoints/mix_start.pt` (9,155),
  `metrics.jsonl` (authoritative event log), model-card README. Loading:
  `train.py --resume <file>` restores model/optimizer/loader/RNG state.
- Benchmark command (final checkpoint, 2026-12-07, same 3090):
  `SCREENING_CORE_BACKEND=triton .venv/bin/python scripts/evaluate.py
  --checkpoint runs/screening_3b_lr9x/final_l3_mix.pt --data-dir
  data/ultrafineweb_3b --out runs/screening_3b_lr9x/evaluation.json` (a
  `--limit 8` smoke preceded it; the module-default `"torch"` reference
  backend is ~60× slower at eval shapes and was aborted for the Triton core,
  which computes the same function).

## Results

| Configuration | Total / trainable params | Consumed tokens | Fixed CE | Target reached? | Time to 3B | GPU-hours | Peak VRAM |
|---|---:|---:|---:|---|---:|---:|---:|
| Control (supplied GQA baseline) | 146,496,016 | 2,999,910,400 | **3.0082439556717873** | reference | 10.58 h | 10.58 | 21.3 GiB (its log) |
| Candidate (screening @9×, this run) | 152,392,240 | 2,999,910,400 | **3.0180228278040886** | **no** (+0.0098) | 21.05 h | 21.05 | 22.80 GiB |
| Ablation: LR bracket (pilot stream, 6.55M tok/arm) | 152,392,240 | 6.55M/arm | 9× 6.1814 best | pilot only | — | ≈0.7 total | 22.7 GiB |
| Ablation: 9× continuation (pilot) | 152,392,240 | 50M | 5.6650 | pilot only | — | ≈0.7 | 22.7 GiB |
| Ablation: nano matched pair @27× (seeds 1337/1338) | 146.5M vs 152.4M | nano budget | GQA 5.8829/5.8784; screening 5.9358/5.9377 | GQA ahead ~0.055 | — | ≈1.2 | — |

Step-matched trajectory (74 common evals, same protocol/data prefix): the gap
peaks at **+0.83** (82M tokens, the WSD cost of 9×), closes to **+0.02** by
819M, reaches a minimum of **+0.0015** at 1.88B (near step-matched parity),
**widens to ~+0.02 through decay** (the baseline descends faster: −0.1529 vs
−0.1176 CE from step 13,000), then recovers partially to **+0.0098** at the
end as both LRs go to zero. Full table: `docs/EXPERIMENT_LOG.md` (2026-12-07);
plot: `results/screening_3b_lr9x/val_ce_vs_tokens.png` with the target line and the
1.50B mixture and 2.10B decay boundaries marked.

### Zero-shot benchmarks (secondary axis)

The supplied frozen harness (`scripts/evaluate.py`, zero-shot, full splits,
batch 16, pinned dataset revisions; the same file that produced the
baseline's `baselines/3b/evaluation.json`) run on the final checkpoint,
scoring full-vocabulary log-likelihoods through the tied embedding —
definitionally identical for both architectures. Screening evaluated through
its fused Triton core (`SCREENING_CORE_BACKEND=triton`), the same numeric
path its validation CE was produced through:

| Task | acc (baseline → screening @9×) | acc_norm (baseline → screening @9×) |
|---|---|---|
| hellaswag | 0.29466 → 0.29695 | 0.32603 → 0.32384 |
| piqa | 0.64853 → 0.64363 | 0.62840 → 0.63711 |
| arc_easy | 0.54630 → 0.54419 | 0.47601 → 0.47769 |
| arc_challenge | 0.21416 → 0.21587 | 0.26365 → 0.26621 |

All eight deltas are within ±0.009 (≤ ~1 standard error; largest |z| ≈ 0.8,
piqa acc_norm) with mixed signs: **statistically indistinguishable**. The
+0.0098 CE loss does not surface at this coarser downstream instrument —
expected in this low-absolute-accuracy regime at 152M params / 3B tokens;
the frozen next-token CE remains the sensitive comparison. Environment:
torch/tokenizers/datasets/flash_attn versions identical to the baseline's
recorded eval environment; disclosed deltas: lm_eval 0.4.13 (PyPI) vs the
baseline's pinned 0.4.14.dev0 snapshot, numpy 2.2.6 vs 2.5.3.
`truncated_requests: 0`; identical per-task sample counts.

### Length extrapolation beyond the trained window (secondary axis)

A student-proposed diagnostic (`scripts/length_extrapolation_probe.py`):
per-position full-vocab CE on identical packed-stream windows at lengths
1024–8192 (4 windows each, bins of 512 positions), crossing the trained
2048-token window. Training-distribution bytes, so absolute CE is not
comparable to the frozen score; the measurement is the relative profile.
Mechanism: screening aggregates through learned per-head distance windows
that reach exactly zero out-of-window plus a norm-capped, unnormalized
aggregate — adding keys cannot dilute it; the baseline's global layers are
NoPE full softmax, so past trained key counts their attention spreads over
keys they never saw.

| Context length | Screening @9× | Baseline GQA | Δ |
|---:|---:|---:|---:|
| 2048 (trained) | 2.9766 | 2.9623 | +0.0143 |
| 4096 | 3.0279 | 3.0298 | −0.0019 |
| 8192 | **3.0202** | **3.3390** | **−0.3188** |
| 16384 | **3.0299** | **4.4891** | **−1.4592** |

Screening's per-position profile beyond the trained window shows **no
position trend** (identical predictions at positions ≤8191 whether the
window is 8192 or 16384; bins wobble only with content difficulty,
2.84–3.19); the baseline is indistinguishable from screening up to ~4k
positions, then **climbs monotonically without bound**: bin means 3.15 →
3.50 → 4.97 → 5.37 → 5.73 → 6.04 → 6.24 at positions 4k–15.9k — the NoPE
softmax globals diluting over untrained key counts. The learned-window
readout from the checkpoint explains it: most heads stayed local (medians
15–46 tokens), but 19/144 heads — concentrated in the late global layers —
learned windows up to 19,313 tokens (wider than even the 16k probe, so the
long-range heads are never saturated) with acceptance thresholds r up to
11.3 (only keys with cosine similarity > ~0.91 pass): selective long-range
screeners whose norm-capped aggregate stays stable over any key count.
Within the trained window the baseline still wins; past it, screening is
length-robust and the baseline is not. Single seed, training-stream bytes,
packed windows crossing document boundaries; full profile and mechanism
table in `results/screening_3b_lr9x/length_extrapolation_16k.json`.

**Collapse search (screening only):** on a fresh disjoint-window family
(offset 1.1e9, stride 65,536), screening stays flat through 65,536 = 32×
the trained window — means 2.862/2.945/2.936/2.957/2.892 at
2048/8192/16384/32768/65536, bin profile 2.03–3.56 with no position trend,
32k and 64k profiles identical at shared positions. Past 32k every head's
window (max 19,313) is saturated, so predictions are stationary and
**no collapse point exists up to 64k**; the only ceiling is the
implementation's unused O(T²) local-mask buffer. (The learned widths
exceeding 2048 is expected: the window is a free per-head scalar —
initialized at 2048 for global heads — and training identified "wide +
flat + selective" shapes; the value beyond the training range is only
weakly identified, while the distance-window function it defines is
exact.)

## Why the candidate cost 2.0× the wall time (attribution analysis)

Same GPU (RTX 3090), same token budget, same systems stack class
(BF16 + fused attention kernels + Liger + `torch.compile` max-autotune) — the
baseline averaged **78,760 tok/s** (10.58 h), the screening arm **39,600
tok/s** (21.05 h). Attribution of the 2.0×:

1. **~1.7× is the architecture's per-token attention cost (algorithmic).**
   Measured directly on the same GPU at decode: 4.92 vs 2.90 ms/token
   (`scripts/kv_decode_probe.py`, cached-vs-fresh diff 0.0 both arms). The
   mechanism computes, for **every query–key pair and every one of 8 heads**:
   L2-normalized cosine similarity, a learned threshold screen
   `relu(1 − r(1 − sim))²`, and a learned cosine distance window — all in
   **FP32 with autocast disabled** (threshold decisions must not flip with
   BF16 rounding, and the cached path must reproduce the frozen evaluation
   exactly), versus the baseline's BF16 tensor-core softmax attention.
2. **5.0× the KV bytes per position (2.5× elements × 2× precision).** The
   baseline shares 2 KV heads (GQA, 64+64 dims) across 8 query heads in BF16:
   512 bytes/layer/position. Screening keeps **per-head** normalized keys and
   values (8 heads × (16 key + 64 value) dims) in **FP32**: 2,560
   bytes/layer/position — exactly the predicted and measured 5.01× (188.7 vs
   37.7 MB at the probe's context). The FP32 factor is forced by the
   exactness constraint above; the per-head factor is the design (each head
   needs its own normalized key/value stream to apply its own screen).
3. **~0.15–0.2× is kernel-engineering headroom, not architecture.** The
   session bought a ≈7× speedup on the screening path itself: eager (only
   mb1 fits, ~6k tok/s) → fused Triton core (mb8, 20,987 tok/s, 3.5×) →
   `torch.compile` max-autotune in the real vehicle (40.8k tok/s stable).
   Remaining GA102 ceilings: mb16 OOM (24 GB), CUDA-graph capture refuted,
   Inductor cannot compile the screening decode graph (one autotune choice
   exceeds GA102 shared memory), and Triton-vs-FlashAttention maturity.

So the throughput penalty is *mostly the algorithm's price* (bounded-cosine
screens in FP32 and 5× KV state), not a missing optimization: both arms ran
fully optimized stacks of the same class. About 10–15% of the gap could
likely be recovered with more kernel work on this GPU; the rest moves with
the architecture.

## Interpretation

- **The 9× WSD bet did not pay off at the full budget.** The pilot-stream
  bracket (optimum 9×–12× at 6.55M tokens/arm, supported by the 50M
  continuation) did not transfer: at 3B tokens the 9× arm converges to a
  *worse* endpoint than the baseline's canonical 1× schedule, and the
  step-matched gap *widened* during decay. This bounds the probe methodology:
  short-run LR rankings are not full-budget rankings (consistent with the
  6600 XT → 3090 drift of +0.234 CE on the nano probe and the nano pair's
  GQA advantage of ~0.055 at 27×).
- **The architecture is not proven worse — the schedule is confounded.** The
  arm tested is (architecture + its probe-tuned LR). A screening arm at a
  lower peak LR is an open, untested variant; `stage1_end.pt` (decay start)
  is preserved precisely to run such continuations cheaply.
- **Representative failures (kept, not hidden):** eager screening fits only
  micro-batch 1 (fusing was mandatory, not optional); CUDA-graph arms crashed
  on GA102; Inductor cannot compile the screening cached-decode graph; the
  two invalid eager probes (<4 updates) were discarded as non-measurements
  and recorded as such.
- **Effect size vs noise:** +0.0098 CE is ~0.3% of the loss, far below the
  early-run gap (+0.83) but above the eval-to-eval wobble (~0.002–0.005);
  the nano pair suggests seed noise ~0.002 on that scale. Single-seed 3B
  evidence, labelled preliminary.

## Cost and limitations

- Main run: **21.05 GPU-hours** (2026-12-06 18:34:24 → 2026-12-07 15:37:17
  CET, no interruption). Pilots and probes on the same rental: ≈5 GPU-hours
  total (LR bracket ≈0.7, 50M continuation ≈0.7, nano pair ≈1.2, fused-core
  and KV probes; per-arm numbers in `docs/EXPERIMENT_LOG.md`). Data
  preparation (1 h 52 min) is CPU and excluded from the GPU timer. Rental
  cost is fixed-price; the box was kept only while a job or a stated wrap-up
  reason was active.
- **Limitations:** single seed (1337) for the 3B comparison — preliminary by
  the deliverables' own standard; the screening arm's full-budget LR optimum
  is unknown; the fused core deviates from eager at the TF32 scale (~1e-3
  per op; the P2/P3 gates bind only like-for-like in FP32) and **all screening
  numbers were produced through the fused core**; decode remains eager+graph
  (screening 4.92 ms/token vs GQA's compiled 1.26); throughput comparisons
  are same-session/same-GPU only.
- **Next experiment that would resolve the largest uncertainty:** from the
  harvested `stage1_end.pt`, run matched ~150M-token decay continuations at
  3× and 1× peak LR against the baseline's own decay arm — it isolates the
  schedule confound at ~1/20th of a full run's cost.

## Artifact index and references

- Checkpoints + metrics + model card: private HF repo
  `FreshMedlar/miniple-screening-3b` (SHA256s in the repo files and
  `manifest` records; `final_l3_mix.pt`
  `44aa853d141a4aac7ac60dd9198a8af0781c833176fcc0d015c2fad505081277`).
- Tracked evidence bundle (committed for reviewers and collaborators):
  `results/screening_3b_lr9x/` — `metrics.jsonl`, `val_ce_vs_tokens.png`,
  `evaluation.json`, `benchmarks.log`, the three length-extrapolation
  JSONs, with a README describing each file and the SHA256 provenance.
- Local small records: `artifacts/screening_3b_lr9x-small/` (authoritative
  `metrics.jsonl`, `_host/environment.txt`, `evaluation/` with
  `evaluation.json`, `benchmarks.log`, the reference-backend console log,
  the limit-8 smoke, and the length-extrapolation probe JSON + console
  log); session console-log mirror:
  `artifacts/box-logs-2026-12-06/` (gitignored by design).
- Experiment ledger: `docs/EXPERIMENT_LOG.md` entries 2026-12-06 (1)–(5) and
  2026-12-07; status: `STATUS.md`; handoff/monitoring record:
  `docs/HANDOFF_2026-12-06.md`.
- Supplied control: `baselines/3b/` (metrics, timing, hardware, hashes —
  labelled *supplied*, not run by us; its canonical data manifest matched).
- W&B mirror: project `miniple`, run `screening_3b_lr9x` (full history
  re-synced after a mid-run egress outage; `metrics.jsonl` authoritative).
- Code: `screening.py`, `screening_fused.py`, `scripts/kv_decode_probe.py`,
  revision `72d0c44` at run start; current `main` head carries the docs.
- References: Nakanishi, *Screening Is Enough*, arXiv:2604.01178; lucidrains
  multiscreen reference v0.2.0 (commit 1ee6aa4, MIT); local reproduction
  `multiscreen-pytorch` (commit 1dfb8f3).
