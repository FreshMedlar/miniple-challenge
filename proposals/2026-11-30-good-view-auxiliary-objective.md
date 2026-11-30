# Experiment proposal — good-view auxiliary objective for next-token pretraining

Status: **DRAFT — not approved, no run started, no GPU allocation granted.**
Gate M0 (corpus pairing audit) has not been run. Nothing below is a measured
result.

- Team / authors: FreshMedlar (student), working copy at course release `v1.1.0`.
- Primary track: **A** — lower loss at the same token budget.
- One-sentence research question: *Does an auxiliary cross-view latent-prediction
  objective over same-content/different-surface-form text pairs already present in
  the training window lower final validation CE at equal tokens, for ≤0.5% extra
  parameters?*
- Hypothesis and mechanism: the training corpus *may* already contain documents
  whose content and whose surface form factorize (the L3 synthetic streams are
  named as multi-style and QA renderings, which is an untested reading of the data
  — gate M0 tests it). Under
  Balestriero & LeCun's Platonic Representation Theorem those are the *good views*
  that make two separately trained encoders converge up to rotation, whereas
  next-token prediction within one document is a JEPA over *bad views*. If the
  good-view signal is real, an auxiliary loss that predicts the latent embedding
  of one view from another (shared trunk, stop-gradient target, variance
  regularizer) should improve the amount of usable structure learned per token and
  therefore lower measured next-token CE at the same budget. Quote of the source
  claim belongs to the paper; the transfer to a 3090-class 146.5M decoder trained
  on 3B tokens is this proposal's unproven hypothesis.
- Primary metric and exact success criterion: final full-vocabulary next-token CE
  on the frozen 128×2048 protocol after exactly **2,999,910,400** predicted tokens,
  compared with the supplied control **3.0082439556717873**. Success = candidate CE
  below the control by more than the measured run-to-run spread. One seed is
  labelled *preliminary* by rule.
- Control and treatment: control = supplied assignment baseline, usable unchanged
  only after all four training-stream SHA256s verify against
  `baselines/3b/data.sha256`; otherwise an unchanged control run on this corpus.
  Treatment = identical code plus the auxiliary head and loss (one main factor).
  Held fixed: data bytes and order, mixture, tokenizer, token accounting, seed
  1337, effective batch 163,840, optimizer groups, learning-rate schedule.
- Parameters (to be verified against the constructed model, not just arithmetic):
  - Auxiliary predictor 640 → 256 → 640, no bias = 163,840 + 163,840 = **327,680**
  - Target projection: none (target is the shared trunk's own embedding, stopped
    out of the graph)
  - Variance/covariance regularizer: **0** parameters
  - Total **146,823,696** (baseline 146,496,016 + 327,680); inside the band
    131,846,415–161,145,617, consuming 0.22% of it. All of it trainable and
    reported as auxiliary. Peak VRAM: to be measured in the pilot.
- Starting seed or checkpoint: seed **1337**, random initialization, no downloaded
  checkpoint, no teacher weights of any kind (track A).
- Data sources/revisions, tokenizer, splits, mixture, repeat exposure: unchanged
  corpus — the four streams pinned by `baselines/3b/data.sha256`
  (`stage1_l2.bin`, `decay_l2.bin`, `decay_l3_qa.bin`, `decay_l3_style.bin`),
  reconstructed with the pinned `prepare_data.py` (L2 revision `02c85641…`, L3
  revision `bc3b1ba9…`), frozen 32,768-token tokenizer, document-disjoint splits,
  single pass, no repeats, no mixture change. **No new data is introduced**, which
  is why this is an A-track objective experiment and not a D-track data change.
- Training token budget, evaluation grid, learning-rate schedule: exactly
  2,999,910,400 predicted tokens = 18,310 updates × 163,840; validation on the
  250-update grid (40,960,000 tokens) plus the exact final budget; baseline
  schedule and optimizer groups unchanged.
- GPU model/allocation, estimated per-run and total GPU-hours: **allocation not
  granted.** Available hardware is `medlar-desktop`, AMD Radeon RX 6600 XT (8 GB)
  via ROCm (torch 2.9.1+rocm6.4) — not the documented RTX 3090. The course's
  10.6 h/run figure does not transfer; per-run hours will be measured with a timed
  reference before any full run is requested. Planned total: M0 (CPU) + nano pilot
  (4 short arms) + 1 full candidate + 1 full ablation, assuming allocation.

## View construction (the experimental object)

Two designs, in order of fidelity to the source theorem. M0 decides which is used.

**V1 — cross-view from within one window (preferred).** If a prepared L3-style or
L3-QA record contains two or more renderings of the same underlying item, both
views sit inside a single 2048-token window already being consumed. The objective
predicts the pooled latent of view B (stop-gradient) from pooled latents at view A,
using the trunk's own final hidden state (`model.py:461`, below the tied output
head). No special mask token is added, no vocabulary or tokenizer change, no extra
corpus positions, no extra forward pass.

**V2 — fallback if M0 finds no aligned pairs.** Two independently span-corrupted
copies of the same window (masked ids replaced by a randomly offset id from the
same window, so no new vocabulary entry is needed). This costs a second forward
pass over already-counted positions: an auxiliary compute cost, not new input
data, by the same accounting precedent as multi-token prediction
(`docs/PROTOCOL.md` "What counts as a token"; `docs/READING.md` §3). Reported as
extra passes.

Either way the views come from the same 2,048-token window, so **no overlapping
extra windows and no additional corpus reads are introduced**; the aux loss sees
only tokens already counted as one exposure. If M0 instead motivates pulling
windows from elsewhere in the document, that becomes extra corpus positions and
must be declared before training, not after.

## Gates and pre-registered decision rules

- **M0 — corpus pairing audit (CPU/network, ~1 h, no GPU).**
  1. Stream a bounded sample of `Ultra-FineWeb-L3-en-Multi-Style-Synthetic` and
     `…-en-QA-Synthetic` (≈2,000 records) and determine whether an alignment key
     exists linking ≥2 renderings of one underlying item.
  2. For each candidate pair, measure content overlap (8-gram Jaccard) and
     surface divergence (style markers, distinct 4-grams) to confirm the pair is
     same-content/different-form rather than a duplicate.
  3. Confirm pair spans fit one 2048-token window and that document boundaries are
     recoverable from the packed files.
  4. Contamination check: no sampled pair may match validation or benchmark text
     (exact or near-duplicate).
  *Rule: no aligned pairs → switch to V2 and record M0 as a negative finding; drop
  the "good views" claim from the write-up and reframe as a self-supervised
  auxiliary-loss test.*
- **M1 — nano pilot** on `scaling/train_scaled.py` (same harness family as the
  existing `scaling/runs/nano`, `nano-control`, `nano-oaerc` arms, ~24.9M tokens
  per arm).
  *Rule: control and candidate each run with 2 seeds; proceed only if
  mean(candidate) < mean(control) − pooled SE, and the auxiliary diagnostics
  (§Diagnostics) show a live, non-collapsed objective. The existing nano arms
  differ by ~0.005 nat single-seed, so a difference below that is declared
  inconclusive before the pilot runs.*
- **M2 — full equal-token run** only after M1 passes, allocation is granted, and
  the four training-stream SHA256s verify.

## Ablation and falsifiers

1. **Parameter- and compute-matched control:** same predictor, same extra
   parameters, same loss weight, but pairs formed by *shuffling* views across
   unrelated documents. If shuffled pairing helps as much as aligned pairing, the
   gain is generic auxiliary regularization, not good views — the mechanism claim
   is falsified and the result is reported as such.
2. **Zero-weight arm:** predictor present, aux weight 0. Confirms the enabled model
   is functionally identical to the baseline at initialization (last predictor
   layer zero-initialized) and that the reported difference is not parameter count.
3. **Loss-weight sensitivity is *not* an ablation arm** until (1) rules in favour;
   tuning the weight against the primary metric before the mechanism is isolated is
   a tuning-budget violation (`docs/PROTOCOL.md` "Evidence and statistical
   interpretation").

## Correctness checks to add with the implementation

- Zero-init functional equivalence: with aux weight 0, final CE on a fixed batch
  matches the unmodified model bit-for-bit (CPU, deterministic).
- Causality of views: view A's pooled embedding is unchanged when view B's span
  tokens are altered (V1) or when the V2 corruption seed changes.
- Gradient isolation: stop-gradient on targets verified numerically; the predictor
  receives no gradient into the frozen target path, and the CE gradient is
  unchanged at weight 0.
- Deterministic, resume-equivalent pair construction: pair selection keyed off the
  loader's document boundaries and a dedicated seeded generator, so a resume at
  update 1,000 reproduces the same pairs.
- Trainer parameter count matches the declared arithmetic
  (`num_total_parameters`); aux parameters land in an explicit optimizer group.
- Validation path untouched: `evaluate()` computes only full-vocabulary
  next-token CE; the auxiliary term never enters the scored metric or the
  benchmark adapter.
- Full CPU test suite, `scripts/check_starter.py`, and
  `scripts/verify_artifacts.py --checkpoints none` pass with the flag off and on
  (default invocation byte-identical to before).

## Diagnostics (not scores)

Log separately, on the same grid as validation: auxiliary loss, predictor weight
norm, per-dimension embedding variance (collapse detector), CKA between view-A and
view-B pooled latents, and the fraction of batches with a usable aligned pair (V1).
These are mechanism diagnostics and are never compared with CE.

## Accounting disclosures

- **Input tokens:** unchanged at 2,999,910,400; V1 introduces no extra passes, V2
  adds one extra forward of already-counted positions (compute only). Number of
  auxiliary prediction events and of pair-positive batches logged.
- **Parameters:** 327,680 auxiliary, counted under total, trainable, and
  auxiliary; no frozen or pretrained component; no teacher.
- **Data:** no mixture change, no new source, no synthetic data added. If V1 pairs
  are used, they are a *property* of the corpus, not an addition to it.
- **Compute:** auxiliary forward/backward cost reported separately; GPU model and
  precision disclosed; timing claims are out of scope at this stage because the
  hardware is not the documented 3090.
- **Microbatch caution:** if 8 GB VRAM forces 10×8 instead of 20×4, the per-source
  microbatch pattern changes which examples share an update. Either preserve the
  logical pattern or declare the data-order change as a combined condition
  (`docs/PROTOCOL.md` "What counts as a token").

## Stopping conditions and target-checkpoint saving

Stop at M0 if no aligned pairs exist (report negative, continue only with the
reframed V2 test). Stop at M1 if the pre-registered rule fails; preserve the
negative result. Stock `latest.pt` every 1,000 updates plus the exact-budget final
checkpoint with SHA256. A null result is pre-declared acceptable and reportable.

## Final evaluation / untouched test plan

Frozen evaluator only: full-vocabulary next-token CE on
`baselines/validation/val_l2.bin`, 128×2048, position-0 targets, via the stock eval
path at batch-20 settings; `scripts/verify_artifacts.py` for the frozen references;
equal-token CE-vs-tokens curve; the full zero-shot four-task suite (HellaSwag
`acc_norm`, PIQA `acc`, ARC-Easy `acc`, ARC-Challenge `acc_norm`) with raw and
normalized accuracy reported under their correct names. Development-set-only
labelling until an instructor-held-out test set exists.

## Rejected variant (recorded so it is not silently revived)

Gram-matrix distillation *from the supplied 3B/50B checkpoints* was considered and
rejected before registration. Both available teachers are next-token models — the
paper's own "bad views" — and this brief's source conclusion is that the best
teacher is the one with the best views, not the most parameters; a teacher present
in the training loop would also put ~293M parameters "present during training"
against the 131.8–161.1M band, and Gram matching has no path to the graded CE.
Cheapest surviving pre-check from that line of work: a CPU-only Gram-spectrum and
CKA measurement between the 3B and 50B checkpoints, which would tell us whether 47B
extra tokens bought any transferable structure within the bad-view family. Not
required by this proposal.

## Primary references and code revisions

- Balestriero, LeCun, "Proving and Improving the Platonic Representation Hypothesis
  with JEPAs", arXiv:2610.39302v1 (submitted 29 Oct 2026) — theorem, good/bad
  views, 42× sample-efficiency claim, 109M text JEPA vs LLMs up to 72B. Read the
  full text before implementing; do not cite its numbers as established on this
  task.
- Huh et al., "The Platonic Representation Hypothesis", arXiv:2405.07987 —
  motivation only; a hypothesis, not a theorem.
- Anti-collapse regularization and predictor/stop-gradient design: VICReg (Bardes
  et al.) and BYOL (Grill et al.). Pin exact revisions before citing in the report.
- Auxiliary-loss accounting precedent: Multi-Token Prediction Done Right
  (`docs/READING.md` §3) and its official Soft-MTP implementation.
- Local conventions: `templates/PROPOSAL.md`, `docs/PROTOCOL.md`,
  `docs/TRACKS.md` §A, `model.py` (`_decoder`, `_build_ple`,
  `_zero_init_residual_projections`), `train.py` (loss path, `evaluate`),
  `scaling/train_scaled.py` (pilot harness).
- Course repo at release `v1.1.0`, this fork, `main` at commit `7a2bdcd`.

## Known risks or uncertainties

- The mechanism may not exist as designed: if the synthetic streams are *not*
  re-renderings of shared content, V1 collapses to V2, which is close to a
  denoising autoencoder and may transfer nothing. M0 is the cheap decision point.
- Expected effect is small; the run-to-run noise floor of this recipe is unmeasured
  (one historical 3B run), and single-seed results are preliminary by rule.
- Extra compute (V2 approximately +40–60% step time) could make the arm *worse* per
  token spent on a consumer GPU; the pilot must measure step time, not assume it.
- Collapse risk: without a variance term the predictor can trivially satisfy the
  loss; the regularizer's weight becomes a second hyperparameter and is deliberately
  held fixed at the paper-inspired default to preserve one main factor.
- 8 GB VRAM may force a smaller physical microbatch, with the data-order consequence
  disclosed above.
- Novelty cuts both ways: the "active spectral sampler" extension is explicitly
  untried in the source and is **out of scope** here until the static objective is
  shown to work.

## Experiment ledger

| Run | Change / hypothesis | Seed | Tokens | GPU-hours | Result / status | Next decision |
|---|---|---:|---:|---:|---|---|
| M0 audit | do L3 synthetic streams contain same-content/different-form pairs? | n/a | ~2,000 records | 0 (CPU) | not started | pairs found → V1; none → V2 + reframed claim |
| data check | verify four training-stream SHA256s vs `baselines/3b/data.sha256` | n/a | n/a | 0 | not started | verify → supplied control is free; else run own control |
| nano control ×2 | unmodified, pilot harness | 1337, 1338 | ~24.9M each | TBD | not started | reference for M1 rule |
| nano candidate ×2 | + auxiliary head and loss | 1337, 1338 | ~24.9M each | TBD | not started | M1 rule vs control |
| nano shuffled-pair | same cost, pairs across unrelated docs | 1337 | ~24.9M | TBD | not started | falsifies the good-view mechanism |
| full control | supplied baseline (unchanged) | 1337 | 3B | 0 if hashes verify | not started | final CE reference |
| full candidate | + auxiliary head and loss | 1337 | 3B | TBD | not started | final CE vs 3.0082439556717873 |
| full ablation | shuffled-pair, same cost | 1337 | 3B | TBD | not started | isolates the mechanism |

## Open question for the professor

Is the authorised allocation one full run or more (candidate + ablation + matched
control), and is the nano pilot series permitted before it? With one run only, the
honest deliverable is a preliminary A-track result plus the M1 mechanism
measurement, not a defended improvement.
