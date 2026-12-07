# results/screening_3b_lr9x — tracked evidence bundle for the report

Small raw records of the 3B screening run (`runs/screening_3b_lr9x`, launched
2026-12-06, finished 2026-12-07), committed so report collaborators get
everything they need from a plain `git clone`. Large artifacts (weights,
console logs, W&B transcript) are deliberately not in git; see the pointers
at the bottom.

| File | What it is |
|---|---|
| `metrics.jsonl` | Authoritative event log of the full 18,310-step run (761 KB): step/tokens/loss/LR/throughput/validation events. Final val CE 3.0180228278040886 at 2,999,910,400 tokens. The baseline's own `metrics.jsonl` lives at `baselines/3b/metrics.jsonl` — replot the comparison from these two. |
| `val_ce_vs_tokens.png` | Validation CE vs consumed tokens, target line 3.0082439556717873, mixture (1.50B) and decay (2.10B) boundaries marked. |
| `evaluation.json` | Zero-shot benchmark outputs of the final checkpoint via the frozen `scripts/evaluate.py` (hellaswag/piqa/arc_easy/arc_challenge, acc + acc_norm; lm_eval 0.4.13 — version delta vs the baseline's pinned 0.4.14.dev0 disclosed in the experiment log). |
| `benchmarks.log` | Console log of that benchmark run (~4 min of scoring through the fused Triton core on the RTX 3090). |
| `length_extrapolation.json` | Length-extrapolation probe, both arms, lengths 1024–8192 (superseded by the 16k file; kept for the record). |
| `length_extrapolation_16k.json` | Both arms, lengths 1024–16384, incl. per-position bin profiles and the screening learned-window/threshold readout. The main table in REPORT.md is built from this file. |
| `length_extrapolation_screening_64k.json` | Screening-only collapse search on a fresh window family, lengths 2048–65536. |

Provenance: SHA256s of all files match the box originals and the HF mirror
(full pre-destroy verification in `docs/EXPERIMENT_LOG.md`, 2026-12-07).

Not in git, on purpose:
- **Weights** (`final_l3_mix.pt`, `stage1_end.pt`, `mix_start.pt`) and the
  model card: private HF repo `FreshMedlar/miniple-screening-3b`
  (checkpoints/ + the same JSONs at the repo root). Ask the owner for access.
- Console logs, W&B transcript, pilot records: the owner's local
  `artifacts/` mirror (gitignored); all their conclusions are already
  extracted into `docs/EXPERIMENT_LOG.md`.
- The baseline GQA checkpoint: re-download any time with
  `python3 scripts/download_checkpoints.py --checkpoint 3b` (SHA256-verified).
