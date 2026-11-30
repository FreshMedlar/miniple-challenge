# Experiment proposal — declared distillation with relational (CKA) alignment

Status: **DRAFT — not approved, no run started, no GPU allocation granted.**
Gates G0 and G1 below must pass before a full 3B run is requested. Nothing here
is a measured result.

- Team / authors: FreshMedlar (student), working copy at course release `v1.1.0`.
- Track label: **A objective, combined condition — declared teacher.** The primary
  metric is the ordinary equal-token A metric, but the treatment uses a supplied
  checkpoint as a teacher, so this is **not** an architecture-only claim and must
  not be ranked as one (`docs/PROTOCOL.md`: "Teacher-generated data is a disclosed
  data condition, not an architecture-only control"). The claim it can support is
  *more information per token via a declared teacher*, not *better model at equal
  data exposure*.
- One-sentence research question: *At a fixed 2,999,910,400-token budget, does
  matching the supplied 50B teacher's hidden-state similarity structure (linear
  CKA) add anything to plain output distillation (KL), as measured by frozen
  next-token CE?*
- Hypothesis and mechanism: KL transfers the teacher's *function*, which is
  well-posed but says nothing about the Platonic claim. Matching CKA transfers the
  teacher's *similarity structure over stimuli*, which the source theorem says is
  the rotation-invariant, transferable part (Balestriero & LeCun, arXiv:2610.39302v1).
  If that structure is worth inheriting, `KL + CKA` beats `KL` alone at equal
  tokens. The paper's own caveat 1 predicts it may not, because next-token
  behaviour reads coordinates through the output head; that prediction is the
  thing being tested, not assumed away.
- Primary metric and exact success criterion: final full-vocabulary next-token CE
  on the frozen 128×2048 protocol after exactly **2,999,910,400** predicted tokens.
  Two pre-registered comparisons, in this order:
  1. **KD vs control** — does the declared teacher help at all? Success = CE below
     the control by more than run-to-run spread.
  2. **KD+CKA vs KD-only** — does the relational term add anything? This is the
     scientific question; a null here is the paper-relevant negative result and is
     pre-declared acceptable.
- Control and treatment: control = supplied assignment baseline, usable unchanged
  only after all four training-stream SHA256s verify against
  `baselines/3b/data.sha256`; otherwise an unchanged control on this corpus.
  Treatments are cumulative stages, one main factor at a time: `KD`, then
  `KD + β·(1 − CKA)`. Held fixed: data bytes and order, mixture, tokenizer, token
  accounting, seed 1337, effective batch 163,840, optimizer groups, schedule.
- The teacher: `baselines/50b/final_l3_mix.pt` (release asset, SHA256
  `957249a427b31e4237063cdc70d789551da6971c3da106a27a8c623d043a7898`, checkpoint
  from step 305,175 / 49,999,872,000 tokens; its own frozen validation CE is
  **2.7997181564569473**, i.e. 0.209 nat better than the student's 3B target on the
  same protocol — the gap this compression is meant to buy). Downloaded and
  verified with `scripts/download_checkpoints.py --checkpoint 50b` and
  `scripts/verify_artifacts.py --checkpoints 50b`. Optional weaker-teacher arm uses
  `baselines/3b/final_l3_mix.pt` (SHA256
  `c548e59d86edd069cdfb2e1a7d30740590106d27a99b0970d33f93fef440905a`).
  **Frozen, `eval()`, `no_grad`, never updated.**
- Parameters: the student is **unchanged at 146,496,016**. CKA is *parameter-free*
  (no projection head, no predictor, no aux head) — the only reason a relational
  term is affordable inside the band at all. Teacher weights (146,496,016, frozen)
  are not part of the student and are not deployed. **Open protocol question:**
  `PROTOCOL.md` counts "all model parameter scalars present during training,
  including frozen model components", so an in-loop teacher means 292,992,032
  parameters "present". A teacher is arguably not a component of the model. This
  requires a written ruling from the instructor before G2; if the answer is no,
  the fallback is offline teacher targets on a bounded position subset (see
  "Fallback" below). Expected peak VRAM: student + ~293 MB BF16 teacher weights +
  tap buffers; to be measured — the 8 GB card may force a smaller physical
  microbatch.
- Starting seed or checkpoint: seed **1337**, random initialization, no pretrained
  initialization of the student (the teacher supplies targets, not weights).
- Data sources/revisions, tokenizer, splits, mixture, repeat exposure: **unchanged
  canonical corpus**, the four streams pinned by `baselines/3b/data.sha256`,
  reconstructed with the pinned `prepare_data.py`; frozen tokenizer; single pass,
  no repeats, no mixture change. No new data is introduced, which is what keeps
  this out of track D. The teacher reads exactly the tokens the student reads.
- Token budget, evaluation grid, schedule: exactly 2,999,910,400 predicted tokens =
  18,310 updates × 163,840; validation on the 250-update grid plus the exact final
  budget; baseline learning-rate schedule and optimizer groups unchanged.
- GPU model/allocation, estimated cost: **allocation not granted.** Available
  hardware is `medlar-desktop`, AMD Radeon RX 6600 XT (8 GB) via ROCm
  (torch 2.9.1+rocm6.4) — not the documented RTX 3090, so no timing claim against
  the supplied 38,094 s and none is attempted. The teacher adds one forward per
  microbatch, so expect a substantial step-time increase; measure it in G1 rather
  than assume it.

## Loss

```
L = CE(student, y)                                     # unchanged scoring path
  + α · T² · KL( softmax(z_t/T) ‖ softmax(z_s/T) )      # carrier: function transfer
  + β · (1 − mean_l CKA_l(H_s, H_t))                    # tested term: structure
```

`α = 0.5`, `T = 2.0`, `β = 0.1`, all fixed a priori and **not tuned against the
validation metric** (tuning budget, `PROTOCOL.md`). `β` ramps linearly from 0 over
the first 500 updates so the term does not act on unformed features; declared as a
schedule, not as tuning.

CKA details:

- Linear CKA on centered float32 features, normalized by Frobenius norms — not raw
  `‖K_s − K_t‖²`, which scales with feature magnitude and lets a wide teacher
  dominate the gradient.
- Stimuli: **S = 256 positions per microbatch**, stratified across the 20 rows,
  identical positions in teacher and student. Never the full 40,960 positions
  (a 40,960² Gram is 1.7 G entries).
- Layers: `{0, 5, 11, 17}` of 18 as the primary set; correspondence is 1:1 because
  both models share the architecture, so no learned map and no projection.
- Read at `model.py:461`-equivalent depth for the student and the teacher's own
  final-norm output; both cast to float32 for the statistic.

## Gates

- **G0 (CPU, no GPU).**
  1. Download and verify the 50B checkpoint; load it through
     `MiniPLEConfig.from_checkpoint` and confirm the config matches the
     pre-change schema (the reservoir fields post-date these checkpoints and must
     be absent or off).
  2. CKA correctness tests: `CKA(X, X) = 1`; `CKA(X, XQ) = 1` for random orthogonal
     `Q`; `CKA(X, aX) = 1`; `CKA(X, X + noise) < 1` and monotone in noise scale;
     agreement with an independent NumPy computation on the same tensors.
  3. **Headroom measurement:** CKA(3B teacher, 50B teacher) per layer on a fixed
     stimulus set. Pre-registered interpretation: the student cannot exceed
     teacher–teacher agreement, so if that number is ≥ 0.95 at the matched layers
     the relational term's remaining headroom is noise-level. In that case run the
     KD arm as primary and report the CKA arm as a diagnostic only, with the
     measured number as the reason.
  4. Zero-weight equivalence: with `α = β = 0` the trainer reproduces the control's
     CE bit-for-bit on a fixed batch.
- **G1 (bounded full-width pilot, ~150,000,000 tokens, 3 arms + 1 falsifier).**
  Arms: control, KD, KD+CKA, and KD+CKA against a **randomly initialized teacher**
  (same parameters, same compute, same loss weights). Rule: proceed to G2 only if
  an arm beats its matched control by more than pilot spread (two seeds per arm if
  the budget allows, otherwise label everything preliminary). The random-teacher
  arm is the mechanism falsifier — if matching a random teacher's Gram helps as
  much, the effect is regularisation, not representation transfer.
- **G2 (full equal-token run).** Requires G1 pass, instructor ruling on the
  in-loop teacher under the parameter-count rule, granted allocation, and the four
  training-stream SHA256s verifying.

## Falsifiers and ablations

1. **Random-teacher CKA** (primary falsifier, above).
2. **Shuffled layer correspondence**: student layer *l* matched to teacher layer
   `π(l)`. If that works as well, layer-specific content is irrelevant and the term
   is a generic smoothness prior.
3. **3B teacher instead of 50B** (weaker teacher, same code): a relational term that
   only pays off with the 10× model is evidence for compression, not for the
   Platonic claim.
4. **β = 0 with the loss code present**: isolates the relational term from the code
   path and from the teacher forward.

## Correctness checks to add with the implementation

- Stop-gradient on teacher taps verified numerically; no gradient path into the
  teacher; teacher in `eval()` with dropout-free behaviour asserted.
- CKA gradient finiteness and magnitude under BF16 autocast: compute the statistic
  in float32 and assert no NaN/Inf over 100 steps on a fixed batch.
- Collapse detector: effective rank and per-dimension variance of student hidden
  states logged every 250 updates; CKA is trivially satisfiable by degenerate
  features, so this must be visible in the log.
- Determinism: fixed position subset from a dedicated seeded generator, so resume
  at update 1,000 reproduces the same stimuli; resume-mismatch guards extended for
  `α`, `β`, `T`, layer set, and teacher hash.
- Trainer parameter count remains exactly 146,496,016 with the loss enabled.
- Validation path untouched: `evaluate()` computes only full-vocabulary next-token
  CE; no teacher forward, no KL, no CKA in the scored path.
- Full CPU test suite, `scripts/check_starter.py`, and
  `scripts/verify_artifacts.py --checkpoints none` pass, plus artifact
  verification with the teacher checkpoint present.

## Accounting and reporting

- **Tokens:** 2,999,910,400 input targets, unchanged; the teacher introduces **no
  additional token exposures** because it reads the same microbatch. Extra passes
  of the same positions (teacher forward) are reported as compute, by the
  multi-token-prediction precedent.
- **Parameters:** student unchanged; teacher reported separately as frozen,
  non-deployed, with its own hash; total present during training declared
  explicitly (292,992,032) and flagged for the instructor's ruling.
- **Compute:** teacher forward and CKA measured and reported separately; no
  multi-GPU; no timing claim against the supplied 3090 numbers.
- **Metrics:** CE, KL, and CKA plotted separately, by candidate count. Perplexity is
  only reported as `exp(CE)`. No composite or auxiliary loss is compared with
  3.0082439556717873.

## Stopping conditions

Stop at G0 if the CKA implementation fails its invariance tests or the teacher does
not load cleanly. Stop at G1 if no arm beats its control; preserve the negative
result. Stop before G2 if the instructor rules the in-loop teacher outside the size
band and no fallback is agreed. A null on the KD+CKA vs KD comparison is a
publishable, pre-declared outcome.

## Fallback if an in-loop teacher is ruled out

Precompute teacher targets on a bounded position subset only (e.g. 5% of positions,
int8 top-16 logits plus per-layer taps for the CKA stimuli), train with the teacher
absent, and report the offline teacher cost separately. This keeps a ~2–3 GB
sidecar instead of 293M parameters in the training process, at the cost of a
sparser distillation signal and a declared deviation from full online KD.

## References

- Balestriero, LeCun, "Proving and Improving the Platonic Representation Hypothesis
  with JEPAs", arXiv:2610.39302v1 (29 Oct 2026) — theorem, good/bad views, the
  42× sample-efficiency claim, the 109M-vs-72B alignment result. Read in full
  before implementing; none of its numbers are claimed for this task.
- Huh et al., "The Platonic Representation Hypothesis", arXiv:2405.07987 —
  motivation only; a hypothesis, not a theorem.
- Kornblith et al., "Similarity of Neural Network Representations Revisited" (2019)
  — the CKA estimator and its reported sensitivity caveats. Pin the exact revision
  before citing.
- Hinton et al., "Distilling the Knowledge in a Neural Network" (2015) — temperature
  and soft-target formulation.
- Auxiliary-loss accounting precedent: `docs/READING.md` §3 (Soft-MTP).
- Local: `docs/PROTOCOL.md`, `docs/TRACKS.md` §A, `model.py`
  (`_decoder`, `MiniPLEConfig.from_checkpoint`), `train.py` (loss path,
  `evaluate`, resume guards), `scripts/evaluate_loss.py` (frozen evaluator).
- Course repo at release `v1.1.0`, this fork, `main`.

## Known risks

- **The interesting term may be null.** The paper's caveat 1 predicts exactly that;
  the KD arm may carry all the gain. Budget for this and report it in that order.
- **Headroom may be invisible.** Two same-architecture models trained on the same
  data with the same objective may already agree at the Gram level, leaving the CKA
  term nothing to transfer. G0c measures this before any GPU hour.
- **Teacher presence and the size band** is an unresolved protocol question, not a
  technical one; it gates G2.
- **VRAM:** 8 GB may force a smaller physical microbatch, changing which sources
  share an update. Preserve the logical 20×4 pattern or disclose the data-order
  change as a combined condition.
- **Compute:** the teacher roughly doubles forward cost; on this GPU a full 3B run
  may be impractical, in which case the honest deliverable is G1 evidence plus a
  preliminary arm comparison — stated now rather than discovered later.
- **Lineage honesty:** a win here is a teacher-information result. It must not
  appear in the same table as architecture-only A results.

## Superseded: good-view auxiliary objective (2026-11-30, not chosen)

An earlier draft of this file proposed an auxiliary cross-view latent-prediction
loss over same-content text pairs already present in the training window. Kept here
so the reasoning is not silently lost:

- V1 required locating two renderings of one item inside a 2,048-token window, but
  the packed streams carry **no document boundary markers**
  (`prepare_data.py:223` uses `add_special_tokens=False`; `train.py:84` only
  overlaps rows by one boundary token), so spans are not recoverable from the
  `.bin` without an offline self-similarity index or a replayed offsets sidecar.
- The mixture is pure L2 for the first 1,500,000,000 tokens (`prepare_data.py:44`),
  so any pair-derived signal could only exist over the second half of the budget.
- V2 (two span corruptions of the same window) is a *bad view* by the source
  paper's own criterion: per-position correspondence makes the identity a
  near-optimal predictor, and the shared content is literal wording, not world
  state.
- The user's decision on 2026-11-30 was to take the declared-distillation route
  instead, which needs no new data, no extra exposures, and no new parameters.

## Experiment ledger

| Run | Change / hypothesis | Seed | Tokens | GPU-hours | Result / status | Next decision |
|---|---|---:|---:|---:|---|---|
| G0a load | verify 50B teacher hash, config schema | n/a | n/a | 0 | not started | fail → stop |
| G0b CKA unit | rotation/scale invariance, NumPy agreement | n/a | n/a | 0 | not started | fail → stop |
| G0c headroom | CKA(3B, 50B) per layer on fixed stimuli | n/a | n/a | 0 | not started | ≥0.95 → KD primary, CKA diagnostic |
| G0d equivalence | α=β=0 reproduces control CE | 1337 | fixed batch | 0 | not started | fail → stop |
| data check | four training-stream SHA256s vs `baselines/3b/data.sha256` | n/a | n/a | 0 | not started | verify → supplied control is free |
| G1 control | unmodified, 150M tokens | 1337 | 150M | TBD | not started | pilot reference |
| G1 KD | + KL, α=0.5, T=2 | 1337 | 150M | TBD | not started | stage 1 effect |
| G1 KD+CKA | + β(1−CKA), β=0.1 | 1337 | 150M | TBD | not started | stage 2 effect |
| G1 random teacher | CKA against randomly initialized teacher | 1337 | 150M | TBD | not started | falsifies mechanism |
| G2 control | supplied baseline (unchanged) | 1337 | 3B | 0 if hashes verify | not started | final CE reference |
| G2 KD | declared teacher, KL only | 1337 | 3B | TBD | not started | stage 1 final |
| G2 KD+CKA | declared teacher, KL + CKA | 1337 | 3B | TBD | not started | stage 2 final |

## Open questions for the professor

1. Does an in-loop frozen teacher count against the 131,846,415–161,145,617
   parameter band (`PROTOCOL.md` counts frozen components present during training)?
2. Is a declared-teacher run acceptable under the track A ranking with an explicit
   "combined condition" label, or should it be reported as track D/combined only?
3. Is the allocation one full run or several arms (KD, KD+CKA, falsifier)?
