"""Scaled-down MiniPLE pilot trainer for local performance prediction.

Trains the same architecture family as the course baseline — MiniPLE blocks
with learned attention sinks and the optional frozen reservoir candidate — at
reduced width/depth, on a small real Ultra-FineWeb pilot stream, evaluating
full-vocabulary CE on the frozen validation stream (read-only).

Purpose of this folder (see scaling/README.md):
  1. verify the candidate (and its no-reservoir control) trains stably,
  2. measure throughput and VRAM as a function of model size on the local GPU,
  3. fit those measurements to predict the cost of the full 147.4M run before
     renting the final GPU.

This is a performance/stability pilot only: pilot losses on a 200M-token prefix
are NOT comparable with the frozen 3B-token protocol scores and must never be
reported as such.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import statistics
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from model import MiniPLE, MiniPLEConfig
from muon import MuonAdamW
from train import MemmapTokenLoader, evaluate, wsd_lr

# Scaled presets. The vocabulary stays 32,768 (the frozen tokenizer is part of
# the architecture's cost structure), attention stays 64-dim GQA with local
# windows, and d_ff/d_model keeps the baseline's 4.8 ratio. "large" keeps the
# baseline's layer pattern exactly.
SIZES = {
    "nano": dict(n_layers=4, d_model=128, d_ff=640, ple_dim=16,
                 n_heads=2, n_kv_heads=1, attention_pattern="GGLL",
                 tokens=25_000_000, micro_batch=16, grad_accum=5),
    "small": dict(n_layers=8, d_model=256, d_ff=1280, ple_dim=32,
                  n_heads=4, n_kv_heads=2, attention_pattern="GGLLLGLL",
                  tokens=50_000_000, micro_batch=20, grad_accum=4),
    "medium": dict(n_layers=12, d_model=384, d_ff=1920, ple_dim=32,
                   n_heads=6, n_kv_heads=2, attention_pattern="GGLLLGLLLGLL",
                   tokens=100_000_000, micro_batch=10, grad_accum=8),
    "large": dict(n_layers=18, d_model=512, d_ff=2560, ple_dim=64,
                  n_heads=8, n_kv_heads=2, attention_pattern="GGLLLGLLLGLLLGLLLG",
                  tokens=150_000_000, micro_batch=10, grad_accum=8),
    # The full course configuration: usable on the local GPU only with a small
    # micro-batch, mainly for a timing reference.
    "full": dict(n_layers=18, d_model=640, d_ff=3072, ple_dim=64,
                 n_heads=8, n_kv_heads=2, attention_pattern="GGLLLGLLLGLLLGLLLG",
                 tokens=20_000_000, micro_batch=4, grad_accum=20),
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--size", choices=sorted(SIZES), default="nano")
    p.add_argument("--train-file", type=Path,
                   default=Path("data/ultrafineweb_pilot/stage1_l2.bin"))
    p.add_argument("--val-file", type=Path,
                   default=Path("baselines/validation/val_l2.bin"))
    p.add_argument("--out-dir", type=Path, default=None,
                   help="Default: scaling/runs/<size>[-control]")
    p.add_argument("--tokens", type=int, default=None,
                   help="Predicted tokens for this run (default: preset)")
    p.add_argument("--micro-batch", type=int, default=None)
    p.add_argument("--grad-accum", type=int, default=None)
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--warmup-tokens", type=int, default=None,
                   help="Default: max(500k, 1%% of the run)")
    p.add_argument("--no-reservoir", action="store_true",
                   help="Disable the frozen reservoir bank (control arm)")
    p.add_argument("--screening", action="store_true",
                   help="Replace GQA attention with Multiscreen screening attention (see screening.py)")
    p.add_argument("--screening-fused", action="store_true",
                   help="With --screening: use the fused core (screening_fused.py; "
                        "docs/OPTIMIZATION_3090.md) - same function, no [B,H,T,T] "
                        "materialization. The eager path stays the default.")
    p.add_argument("--compile", choices=["off", "default", "reduce-overhead", "max-autotune"],
                   default="off",
                   help="torch.compile the model with this Inductor mode ('off' keeps eager). "
                        "The optimizer is built on the uncompiled model (MuonAdamW routes "
                        "parameters by module type and raw name). Compilation happens lazily "
                        "on the first step, so its cost is inside the run's wall time.")
    p.add_argument("--save-weights", action="store_true",
                   help="Save the final model state_dict and config to <out-dir>/model.pt")
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--muon-lr", type=float, default=8e-4)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--eval-tokens", type=int, default=2_000_000,
                   help="Full-vocab validation every this many tokens")
    p.add_argument("--eval-sequences", type=int, default=32)
    p.add_argument("--log-tokens", type=int, default=1_000_000)
    p.add_argument("--device", default="auto")
    p.add_argument("--dtype", choices=["auto", "bf16", "fp32"], default="auto")
    p.add_argument("--seed", type=int, default=1337)
    args = p.parse_args()
    preset = SIZES[args.size]
    args.tokens = preset["tokens"] if args.tokens is None else args.tokens
    args.micro_batch = preset["micro_batch"] if args.micro_batch is None else args.micro_batch
    args.grad_accum = preset["grad_accum"] if args.grad_accum is None else args.grad_accum
    args.warmup_tokens = (max(500_000, args.tokens // 100)
                          if args.warmup_tokens is None else args.warmup_tokens)
    if args.out_dir is None:
        if args.screening:
            suffix = "-screening-fused" if args.screening_fused else "-screening"
            name = args.size + suffix
        elif args.no_reservoir:
            name = args.size + "-control"
        else:
            # Keep the "-oaerc" suffix: it names the orthogonal/log-leak bank
            # construction and keeps new runs distinct from the historical
            # Gaussian-bank run directories (e.g. scaling/runs/nano).
            name = args.size + "-oaerc"
        args.out_dir = Path("scaling/runs") / name
    return args


def choose_device(spec: str) -> torch.device:
    if spec != "auto":
        return torch.device(spec)
    return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


def choose_dtype(spec: str, device: torch.device):
    if spec == "bf16":
        return torch.bfloat16
    if spec == "fp32":
        return torch.float32
    if device.type == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32
    return torch.float32


def autocast_context(device: torch.device, dtype: torch.dtype):
    if device.type == "cuda" and dtype == torch.bfloat16:
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return torch.autocast(device_type="cpu", enabled=False)


def log_metrics(out_dir: Path, event: str, **values) -> None:
    record = {"time_unix": time.time(), "event": event, **values}
    with (out_dir / "metrics.jsonl").open("a") as stream:
        stream.write(json.dumps(record, allow_nan=False) + "\n")


def main():
    args = parse_args()
    preset = SIZES[args.size]
    device = choose_device(args.device)
    dtype = choose_dtype(args.dtype, device)
    if args.screening_fused and not args.screening:
        raise ValueError("--screening-fused requires --screening")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_float32_matmul_precision("high")

    cfg = MiniPLEConfig(
        vocab_size=32_768, max_seq_len=args.seq_len,
        n_layers=preset["n_layers"], d_model=preset["d_model"], d_ff=preset["d_ff"],
        n_heads=preset["n_heads"], n_kv_heads=preset["n_kv_heads"],
        attention_pattern=preset["attention_pattern"], ple_dim=preset["ple_dim"],
        attn_backend="auto", loss_backend="auto",
        reservoir_enabled=not args.no_reservoir,
        screening_enabled=args.screening,
        screening_fused=args.screening_fused,
    )
    model = MiniPLE(cfg).to(device)
    trainable = model.num_parameters()
    frozen = model.num_frozen_parameters()
    total = model.num_total_parameters()

    tokens_per_step = args.micro_batch * args.seq_len * args.grad_accum
    total_steps = args.tokens // tokens_per_step
    if total_steps < 4:
        raise ValueError("token budget is smaller than four optimizer updates")
    warmup_steps = max(1, math.ceil(args.warmup_tokens / tokens_per_step))
    # Compact WSD schedule with the baseline's 70/30 stable/decay split.
    stable_steps = max(warmup_steps + 1, int(total_steps * 0.7))
    eval_steps = max(1, args.eval_tokens // tokens_per_step)
    log_steps = max(1, args.log_tokens // tokens_per_step)

    optimizer = MuonAdamW(
        model, lr=args.lr, muon_lr=args.muon_lr,
        weight_decay=args.weight_decay, betas=(0.9, 0.95),
        momentum=0.95, ns_steps=5,
        compile_ns=device.type == "cuda",
    )
    if args.compile != "off":
        # Compile only after MuonAdamW has seen the raw module: the optimizer
        # routes parameters by module type and name and reads model.cfg, all of
        # which an OptimizedModule would hide behind the _orig_mod prefix.
        model = torch.compile(model, mode=args.compile)

    train_loader = MemmapTokenLoader(
        args.train_file, args.micro_batch, args.seq_len, device, seed=args.seed)
    # The frozen validation stream is used read-only, from position 0.
    val_loader = MemmapTokenLoader(
        args.val_file, min(args.eval_sequences, 16), args.seq_len, device, seed=args.seed)

    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    variant = ("screening-fused" if args.screening and args.screening_fused else
               "screening" if args.screening else
               "none" if args.no_reservoir else "oaerc")
    run_name = f"{args.size}-{variant}"
    header = {
        "run": run_name, "size": args.size, "reservoir": not args.no_reservoir,
        "screening": args.screening, "screening_fused": args.screening_fused,
        "compile": args.compile,
        "seed": args.seed, "device": str(device), "gpu": gpu_name,
        "torch": torch.__version__, "dtype": str(dtype),
        "tokens_per_step": tokens_per_step, "total_steps": total_steps,
        "warmup_steps": warmup_steps, "stable_steps": stable_steps,
        "trainable_params": trainable, "frozen_params": frozen, "total_params": total,
        "seq_len": args.seq_len, "micro_batch": args.micro_batch,
        "grad_accum": args.grad_accum, "planned_tokens": total_steps * tokens_per_step,
        "model_config": asdict(cfg),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(header, indent=2) + "\n")
    print(f"[{run_name}] {total:,} total params ({trainable:,} trainable) | "
          f"{total_steps:,} steps x {tokens_per_step:,} tokens | {gpu_name}")

    model.train()
    optimizer.zero_grad(set_to_none=True)
    # Cudagraph trees overwrite graph output buffers on replay; the token
    # embedding output is multiply-used across the grad-accum microbatches, so
    # every invocation must start a new "step" (the fix named by PyTorch's own
    # error in the 2026-12-01 reduce-overhead probe; docs/OPTIMIZATION_3090.md
    # §1.2). Not yet exercised on a GPU after this change.
    cudagraph_mode = (device.type == "cuda"
                      and args.compile in ("reduce-overhead", "max-autotune"))
    run_start = time.perf_counter()
    window_tokens, window_start = 0, time.perf_counter()
    window_losses, tok_s_windows = [], []
    val_curve = []

    for step in range(total_steps):
        lr_factor = wsd_lr(step, total_steps, stable_steps, 1.0, warmup_steps)
        for group in optimizer.param_groups:
            group["lr"] = group.get("initial_lr", args.lr) * lr_factor

        loss_accum = torch.zeros((), device=device, dtype=torch.float32)
        for _ in range(args.grad_accum):
            if cudagraph_mode:
                torch.compiler.cudagraph_mark_step_begin()
            x, y = train_loader.next_batch()
            with autocast_context(device, dtype):
                loss = model(x, y) / args.grad_accum
            loss_accum.add_(loss.detach().float())
            loss.backward()

        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), args.grad_clip, foreach=(device.type == "cuda"),
            error_if_nonfinite=True,
        )
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        window_tokens += tokens_per_step
        # loss_accum already holds the mean microbatch loss (each microbatch was
        # divided by grad_accum), so no further division here.
        window_losses.append(float(loss_accum.item()))

        if (step + 1) % log_steps == 0:
            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - window_start
            tok_s = window_tokens / max(elapsed, 1e-9)
            tok_s_windows.append(tok_s)
            avg_loss = statistics.fmean(window_losses)
            peak = ""
            if device.type == "cuda":
                peak = f" | peak {torch.cuda.max_memory_allocated()/2**30:.2f} GiB"
                torch.cuda.reset_peak_memory_stats()
            processed = (step + 1) * tokens_per_step
            print(f"step {step+1:6d}/{total_steps} | tokens {processed/1e6:8.2f}M | "
                  f"loss {avg_loss:.4f} | lr {args.lr*lr_factor:.2e} | "
                  f"grad {float(grad_norm):.2f} | {tok_s:,.0f} tok/s{peak}")
            log_metrics(args.out_dir, "train", step=step + 1, tokens=processed,
                        loss=avg_loss, lr=args.lr * lr_factor,
                        grad_norm=float(grad_norm), tokens_per_second=tok_s)
            window_tokens, window_start = 0, time.perf_counter()
            window_losses = []

        if (step + 1) % eval_steps == 0 or step + 1 == total_steps:
            val_ce = evaluate(model, val_loader, args.eval_sequences, device, dtype)
            val_curve.append({"tokens": (step + 1) * tokens_per_step, "ce": val_ce})
            print(f"  validation CE: {val_ce:.4f} | ppl {math.exp(min(val_ce, 20)):.2f}")
            log_metrics(args.out_dir, "validation", step=step + 1,
                        tokens=(step + 1) * tokens_per_step, loss=val_ce,
                        perplexity=math.exp(min(val_ce, 20)),
                        sequences=args.eval_sequences, full_vocabulary=True)

    steady_tok_s = statistics.median(tok_s_windows[1:]) if len(tok_s_windows) > 1 else (
        tok_s_windows[0] if tok_s_windows else 0.0)
    summary = dict(header)
    summary.update({
        "completed_tokens": total_steps * tokens_per_step,
        "wall_seconds": time.perf_counter() - run_start,
        "steady_tokens_per_second": steady_tok_s,
        "final_train_loss": statistics.fmean(window_losses) if window_losses else None,
        "validation_curve": val_curve,
        "final_validation_ce": val_curve[-1]["ce"] if val_curve else None,
    })
    if device.type == "cuda":
        summary["peak_vram_gib"] = torch.cuda.max_memory_allocated() / 2**30
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if args.save_weights:
        # Weights stay out of Git (*.pt is gitignored); the config travels with
        # the state_dict so the arm can be re-constructed exactly.
        torch.save({"model_config": asdict(cfg), "model_state": model.state_dict()},
                    args.out_dir / "model.pt")
        log_metrics(args.out_dir, "weights_saved", path="model.pt",
                    trainable_params=trainable, total_params=total)
    log_metrics(args.out_dir, "complete", tokens=summary["completed_tokens"],
                steady_tokens_per_second=steady_tok_s,
                final_validation_ce=summary["final_validation_ce"])
    print(f"[{run_name}] done: {summary['completed_tokens']:,} tokens | "
          f"steady {steady_tok_s:,.0f} tok/s | final val CE {summary['final_validation_ce']:.4f}")


if __name__ == "__main__":
    main()
