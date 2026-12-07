"""Context-length extrapolation probe: next-token CE vs sequence length.

Measures full-vocabulary next-token CE of a trained checkpoint on identical
packed-stream windows of increasing length, including lengths beyond the
2048-token trained window. This is a *diagnostic* on training-distribution
bytes: it is NOT the frozen validation protocol and the absolute CE is not
comparable to the assignment score. The measurement is the *relative* CE
profile of one architecture against the other as context length grows.

Mechanism under test (see docs/EXPERIMENT_LOG.md for the analysis):
screening attention aggregates through learned per-head distance windows that
reach exactly zero out-of-window, so its receptive field does not grow with
sequence length; the GQA baseline's global layers are NoPE full softmax, so
beyond the trained length they must average over keys they never saw in
training.

Implementation notes (disclosed in the output JSON):
- both models are constructed with ``max_seq_len = max(lengths)`` so the RoPE
  cache, the local-mask buffer, and the length guard cover the probe lengths;
  weights are untouched. For the baseline this only *extends* the RoPE cache
  (positions 0..2047 are identical; local layers only ever use offsets below
  their 256 sliding window, so the extension is inert for them).
- screening restores ``window_threshold`` to the trained max_seq_len after
  construction; at the probe's larger max_seq_len the threshold would
  otherwise switch MiPE on for heads whose learned window is >= the trained
  length, changing the trained function.
- CE is computed exactly like scripts/evaluate.py: hidden states from
  ``_decoder`` scored against the tied token embedding in FP32 chunks.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screening-checkpoint", type=Path,
                        default=Path("runs/screening_3b_lr9x/final_l3_mix.pt"))
    parser.add_argument("--baseline-checkpoint", type=Path,
                        default=Path("baselines/3b/final_l3_mix.pt"))
    parser.add_argument("--arms", choices=("both", "screening", "baseline"),
                        default="both")
    parser.add_argument("--data", type=Path,
                        default=Path("data/ultrafineweb_3b/stage1_l2.bin"),
                        help="Packed uint16 training-stream token file")
    parser.add_argument("--offset", type=int, default=1_000_000_000,
                        help="Token offset of the first window")
    parser.add_argument("--stride", type=int, default=16_384,
                        help="Token stride between window starts")
    parser.add_argument("--seqs", type=int, default=4,
                        help="Windows per length (same starts across lengths)")
    parser.add_argument("--lengths", type=int, nargs="+",
                        default=[1024, 2048, 4096, 8192])
    parser.add_argument("--bin-size", type=int, default=512)
    parser.add_argument("--chunk", type=int, default=1024,
                        help="Positions per CE chunk (memory control)")
    parser.add_argument("--screening-core", choices=("triton", "torch"),
                        default="triton",
                        help="screening_fused backend for the screening arm")
    parser.add_argument("--out", type=Path, default=Path("runs/length_extrapolation.json"))
    return parser.parse_args()


def load_model(checkpoint: Path, probe_max_len: int, device):
    """Build the checkpoint's model with buffers sized for the probe lengths."""
    import torch
    from model import MiniPLE, MiniPLEConfig

    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    trained_max_len = int(state["model_config"]["max_seq_len"])
    cfg = MiniPLEConfig.from_checkpoint(state["model_config"])
    cfg.max_seq_len = probe_max_len
    cfg.gradient_checkpointing = False
    if not cfg.screening_enabled:
        cfg.attn_backend = "flash" if device.type == "cuda" else "sdpa"
    model = MiniPLE(cfg)
    model.load_state_dict(state["model"], strict=True)
    model.to(device).eval()
    if cfg.screening_enabled:
        # Keep the trained MiPE threshold: at probe_max_len the constructor
        # would otherwise activate MiPE for heads with window >= trained_len.
        for block in model.blocks:
            block.attn.window_threshold = float(trained_max_len)
    return model, cfg, trained_max_len, int(state["step"])


def screening_mechanism(model) -> list[dict]:
    """Per-layer/per-head learned windows, acceptance widths, output scales."""
    import torch

    rows = []
    for index, (kind, block) in enumerate(zip(model.cfg.attention_pattern, model.blocks), start=1):
        attn = block.attn
        windows = attn.log_window.detach().float().exp().tolist()
        acceptance = (attn.log_inverse_acceptance_width.detach().float().exp() + 1.0).tolist()
        scales = attn.log_head_wise_scale.detach().float().exp().tolist()
        for head, (w, r, s) in enumerate(zip(windows, acceptance, scales)):
            rows.append({"layer": index, "kind": kind, "head": head,
                         "window": w, "acceptance_r": r, "scale": s})
    return rows


def position_ce(model, tokens, chunk: int, device):
    """Per-position full-vocab CE of one packed window (targets shifted by 1).

    Whole scoring path inside one inference_mode + autocast block, mirroring
    scripts/evaluate.py: F.linear against the tied embedding with grad
    tracking off, logits upcast to FP32 before the CE.
    """
    import torch
    import torch.nn.functional as F

    inputs = torch.tensor(tokens[:-1], device=device).unsqueeze(0)
    targets = torch.tensor(tokens[1:], device=device)
    with torch.inference_mode(), torch.autocast(device.type, dtype=torch.bfloat16,
                                                enabled=device.type == "cuda"):
        hidden = model._decoder(inputs)[0]
        ces = []
        for start in range(0, hidden.size(0), chunk):
            rows = hidden[start:start + chunk]
            logits = F.linear(rows, model.token_embedding.weight).float()
            ces.append(F.cross_entropy(logits, targets[start:start + rows.size(0)],
                                       reduction="none"))
        # clone() exits inference-tensor land so numpy access is legal outside.
        ce = torch.cat(ces).cpu().clone()
    return ce.numpy()


def main() -> None:
    args = parse_args()
    # screening_fused reads SCREENING_CORE_BACKEND at import time, so the
    # backend must be selected before model/screening are imported.
    os.environ["SCREENING_CORE_BACKEND"] = args.screening_core
    import torch

    if args.seqs < 1 or args.bin_size < 1 or args.chunk < 1:
        raise SystemExit("--seqs, --bin-size and --chunk must be positive")
    if sorted(args.lengths) != args.lengths or len(set(args.lengths)) != len(args.lengths):
        raise SystemExit("--lengths must be strictly increasing")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    stream = np.memmap(args.data, dtype=np.uint16, mode="r")
    available = int(stream.size)
    need = args.offset + (args.seqs - 1) * args.stride + max(args.lengths)
    if need > available:
        raise SystemExit(f"need {need:,} tokens, {args.data} has {available:,}")
    starts = [args.offset + i * args.stride for i in range(args.seqs)]

    arms = ("screening", "baseline") if args.arms == "both" else (args.arms,)
    report = {
        "diagnostic": "context-length extrapolation (NOT the frozen protocol)",
        "data": {"path": str(args.data), "offset": args.offset,
                 "stride": args.stride, "seqs": args.seqs,
                 "disclosure": "training-stream bytes, seen during training; "
                               "packed windows cross document boundaries"},
        "lengths": args.lengths,
        "bin_size": args.bin_size,
        "device": {"name": torch.cuda.get_device_name(0) if device.type == "cuda"
                   else "cpu", "type": device.type},
        "screening_core": args.screening_core,
        "arms": {},
    }

    for arm in arms:
        checkpoint = (args.screening_checkpoint if arm == "screening"
                      else args.baseline_checkpoint)
        if not checkpoint.is_file():
            raise SystemExit(f"missing checkpoint for {arm} arm: {checkpoint}")
        model, cfg, trained_max_len, step = load_model(checkpoint, max(args.lengths), device)
        entry = {
            "checkpoint": str(checkpoint), "step": step,
            "trained_max_seq_len": trained_max_len,
            "construction_disclosure": (
                "screening: max_seq_len raised for buffers, window_threshold "
                "restored to the trained value" if cfg.screening_enabled else
                "baseline: RoPE cache extended to the probe max length "
                "(positions 0..trained-1 identical; locals never exceed their "
                "sliding window)"),
            "per_length": {},
        }
        if cfg.screening_enabled:
            entry["learned_mechanism"] = screening_mechanism(model)
        for length in args.lengths:
            sums = []
            profiles = []
            for start in starts:
                tokens = np.asarray(stream[start:start + length], dtype=np.int64)
                ce = position_ce(model, tokens, args.chunk, device)
                sums.append(float(ce.mean()))
                n_bins = math.ceil(ce.size / args.bin_size)
                profile = [float(ce[i * args.bin_size:(i + 1) * args.bin_size].mean())
                           for i in range(n_bins)]
                profiles.append(profile)
            entry["per_length"][str(length)] = {
                "mean_ce": sum(sums) / len(sums),
                "mean_ce_per_seq": sums,
                "bin_profile_avg": [sum(p[b] for p in profiles) / len(profiles)
                                    for b in range(len(profiles[0]))],
            }
            print(f"{arm:>10} L={length:5d} mean CE {sum(sums)/len(sums):.4f}", flush=True)
        report["arms"][arm] = entry
        del model

    # Internal causality check: CE of the first bin must match across lengths.
    for arm, entry in report["arms"].items():
        first_bins = [entry["per_length"][str(length)]["bin_profile_avg"][0]
                      for length in args.lengths]
        entry["causality_check_first_bin_max_delta"] = max(first_bins) - min(first_bins)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({arm: {k: v["mean_ce"] for k, v in entry["per_length"].items()}
                      for arm, entry in report["arms"].items()}, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
