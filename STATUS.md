# STATUS — read this first

Last updated: 2026-12-06 (5), ~23:30 UTC — the 3B screening run is **in
flight** on the rented 3090 (launched 17:34 UTC; step ~5,140/18,310, ~842M
tokens, ~40.8k tok/s, ETA ~14:00–15:00 UTC Dec 7). The handoff for whoever
continues the session is **`docs/HANDOFF_2026-12-06.md`** (run position,
monitoring protocol, resume command, standing instructions). Full history:
`docs/EXPERIMENT_LOG.md`.

## Situation

- Primary track **A** (lower loss at equal tokens). **One active candidate:
  screening** (Multiscreen attention, `--screening`, 152,392,240 params,
  +4.0% over the GQA baseline). Reservoir/distillation candidates live on
  `preserved-candidates`; nothing on `main` references them.
- **The student's objective is fixed:** train the screening recipe on the
  3B-token budget with an optimally tuned LR. The GQA/standard-transformer
  arms are not of interest beyond matched controls.
- **LR answer (this session, full preset, pilot stream):** bracket
  1×→104× puts the optimum at **9×–12×; pre-registered peak 5.4e-3 (9×)**.
  Nano-scale turnover (81×–104×) does NOT transfer to the full preset; the
  paper's fixed 0.0625 is measurably worse here. A 50M continuation at 9×
  reached val CE **5.6650**, confirming the ranking at 5× the probe budget.
- **3B run (in flight on the rented 3090):** `data/ultrafineweb_3b` was
  rebuilt on-box (1 h 52 min); `--validate-data-only` passed and **all six
  SHA256s matched**; the gate launched `runs/screening_3b_lr9x` at 17:34:12
  UTC. Config: `train.py --lr 5.4e-3 --screening --screening-fused --attn
  flash --loss-backend liger --dtype bf16 --compile
  max-autotune-no-cudagraphs --wandb online`, canonical defaults elsewhere
  (mb20×ga4 = the tuned 163,840-token batch, warmup 10M, `latest.pt` every
  1000 updates, seed 1337). Measured: ~40.8k tok/s steady, 22.72 GiB flat,
  grads calm at 9×; step-matched val-CE gap vs the baseline settled at
  ~+0.02 after the early WSD lag.
- **Nano matched pair at 27× (two seeds):** GQA 5.8829/5.8784 vs screening
  5.9358/5.9377 — GQA wins by ~0.055 (~25× seed noise) at 27×. The 6600 XT's
  5.7017 did not reproduce on the 3090 (+0.234 drift): 40-step probes
  transfer across platforms, long runs do not.
- **KV decode path: GPU-verified** (was the last open caveat). Eager decode +
  CUDA-graph capture, autocast(bf16): screening 4.92 ms/token vs GQA 2.90,
  cached-vs-fresh max abs diff **0.0** both arms; cache 188.7 vs 37.7 MB
  (the predicted 5×). Negative: inductor max-autotune cannot compile the
  screening cached-decode graph (Triton CompilationError; one choice exceeds
  GA102 shared memory) — the eager+graph path is the working one. Probe:
  `scripts/kv_decode_probe.py`.
- Fused core: GPU-verified (P2/P3 gates pass; TF32-floor disclosure stands);
  fused mb8 = 20,987 tok/s at 2.89 GiB (3.5× eager mb1, the only fitting
  eager batch). Cudagraph arms refuted on GA102; mb16 OOMs — mb8 is the
  largest fitting fused batch in the scaled vehicle.
- Baseline control CE **3.0082439556717873** at 2,999,910,400 tokens is the
  frozen A-metric reference; the 3B screening run's final CE compares
  against it.
- Weights are gitignored, never push. `main` is at the session's latest
  (handoff + launch record + endpoint revert), pushed to `origin/main`,
  and the box checkout is pulled level with it.

## Key numbers (3090, pilot stream, seed 1337 unless noted)

| Measurement | Value |
|---|---|
| Full-preset LR bracket (6.55M tokens/arm) | 1× 6.7346, 3× 6.3688, 6× 6.2116, **9× 6.1814**, 12× 6.1840, 27× 6.2566, 81× 6.2386, 104× 6.2204 |
| 9× continuation, 50M tokens | final val CE **5.6650**, 20.5k tok/s steady |
| train.py screening mini (mb20×ga4, compile) | ~34k tok/s, 22.7 GiB peak |
| Nano matched pair @27×, seeds 1337/1338 | GQA 5.8829/5.8784; screening 5.9358/5.9377 |
| Nano LR probes | 1× 9.047, 3× 7.400, 9× 6.671, 27× 6.436, 81× 6.390, 104× 6.389 |
| KV decode (b=2, 512 prompt, eager+graph) | GQA 2.90 ms/tok; screening 4.92 ms/tok; diff 0.0; caches 37.7/188.7 MB |
| Fused P2/P3 (3090, FP32 like-for-like) | forward 1.55e-7 / backward 5.43e-7; TF32-vs-TF32 floor ~5e-3 |

## Next steps (in order)

1. **Continue monitoring `runs/screening_3b_lr9x` per
   `docs/HANDOFF_2026-12-06.md`** (~40.8k tok/s, ~14:00–15:00 UTC Dec 7
   finish): chain/run logs, val CE per 250 updates, disk, wandb mirror. On a
   crash: same command + `--resume runs/screening_3b_lr9x/latest.pt`. Do not
   abort or re-tune on mid-run numbers; the cooldown (step 12,817+) decides.
2. When it finishes: record the final val CE against the frozen baseline
   3.0082439556717873 (a loss is a legitimate finding — it bounds the probe
   methodology), harvest `runs/screening_3b_lr9x`, append EXPERIMENT_LOG,
   update this file, commit/push, pull on the box.
3. Rental wrap-up: the student chooses stop vs destroy only after the
   harvest is confirmed complete (their standing instruction: never stop or
   destroy while the run is alive).

## Open caveats

- The 3B run is **in flight, not a result**: its final CE does not exist
  yet; the LR was tuned on 6.55M-token probes (the 50M continuation supports
  transfer; the 3B run is the registered comparison).
- Single-seed evidence; the nano pair is two-seed. Platform drift is real:
  long runs do not transfer across GPUs (6600 XT vs 3090, +0.234 CE);
  throughput comparisons are valid only within a same-session matched pair.
- Invalid probes disclosed: eager screening mb8/mb4 (my <4-updates
  token-budget error) — not measurements; the P0d-mini train.py repeat was
  skipped at the student's request.
- Fused-core numerics: deviates from eager at the TF32 scale (~1e-3/op); the
  P2/P3 gates bind only in like-for-like precision. Disclose wherever a
  fused-core number appears. All screening arms above train through the
  fused core.
- Inductor cannot compile the screening cached-decode graph (max-autotune);
  decode runs eager+graph. GQA compiles (1.26 ms/tok).
- `train.py` differs from control revision `ab78ea3` (init.pt + log line +
  reservoir wiring removed); disclosed software difference, inside the
  timed region for Track-C comparisons.
- `test_prepare_data` still cannot run under the student's local pyenv
  python (missing `tokenizers`); run suites in the box venv.
- Checkpoints from reservoir-bank-enabled lineage (2026-12-02 nano run)
  resume only on `preserved-candidates`; baseline/screening checkpoints
  restore on `main`.
