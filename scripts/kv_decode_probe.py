"""One-shot GPU probe for the cached decoding path (KVGenerator, inference.py).

CPU proof lives in tests/test_screening_cache.py: cached prefill equals the
fresh-window forward and single-token decode equals re-running it. This probe
adds what only a GPU can show: the Triton cache-path kernel, the scatter write,
CUDA-graph capture of the decode step (KVGenerator.prepare/generate), and the
per-token decode latency for the screening model vs the GQA baseline at the
full course preset. Random weights (latency is weight-independent), greedy
sampling (temperature 0) so runs are deterministic.

forward_cached appends tokens to the cache and projects only the final
position ([B, V]); the agreement check therefore compares the fresh forward's
last-position logits against it.

Model calls run under torch.autocast(bfloat16), exactly like training
(train.py): the screening core computes in FP32 by design and exits into BF16
projections, which only type-checks under autocast. ``--no-compile`` runs the
decode step eager — use it where inductor fails on the screening decode graph
(measured 2026-12-06, RTX 3090, torch 2.8.0+cu128: max-autotune raises a Triton
CompilationError in the cached screening kernel, while eager + CUDA-graph
capture works for both arms).

Measured there (batch 2, 512-token prompt, eager decode + captured graph):
GQA 2.90 ms/token, screening 4.92 ms/token, cached-vs-fresh max abs diff 0.0
both arms, cache 37.7 MB vs 188.7 MB; compiled GQA leg 1.26 ms/token.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from model import MiniPLE, MiniPLEConfig
from inference import KVGenerator

FULL = dict(n_layers=18, d_model=640, d_ff=3072, ple_dim=64, n_heads=8,
            n_kv_heads=2, attention_pattern="GGLLLGLLLGLLLGLLLG")


def build(screening: bool) -> MiniPLE:
    cfg = MiniPLEConfig(vocab_size=32768, max_seq_len=2048, **FULL,
                        screening_enabled=screening,
                        screening_dim_keys=16, screening_dim_values=64)
    torch.manual_seed(1337)
    model = MiniPLE(cfg)
    return model.to(device="cuda", dtype=torch.bfloat16).eval()


def cache_bytes(cache) -> int:
    total = 0

    def add(x):
        nonlocal total
        if torch.is_tensor(x):
            total += x.numel() * x.element_size()
        elif isinstance(x, (list, tuple)):
            for y in x:
                add(y)
        elif isinstance(x, dict):
            for y in x.values():
                add(y)

    add(cache)
    return total


def timed(fn) -> float:
    torch.cuda.synchronize()
    start = time.perf_counter()
    fn()
    torch.cuda.synchronize()
    return time.perf_counter() - start


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--prompt-tokens", type=int, default=512)
    ap.add_argument("--short-tokens", type=int, default=32)
    ap.add_argument("--long-tokens", type=int, default=96)
    ap.add_argument("--val-file", type=Path,
                    default=Path("baselines/validation/val_l2.bin"))
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--out", type=Path,
                    default=Path("scaling/runs/timing/kv-decode-probe.json"))
    args = ap.parse_args()

    ids = torch.from_numpy(np.fromfile(args.val_file, dtype=np.uint16).astype(np.int64))
    need = args.batch_size * args.prompt_tokens
    if ids.numel() < need:
        raise SystemExit(f"validation stream too short: {ids.numel()} < {need}")
    prompt = ids[:need].view(args.batch_size, args.prompt_tokens).cuda()

    results = {
        "batch_size": args.batch_size,
        "prompt_tokens": args.prompt_tokens,
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "compile_decode": not args.no_compile,
        "autocast": "bfloat16",
        "arms": {},
    }
    for name, screening in (("gqa", False), ("screening", True)):
        model = build(screening)
        gen = KVGenerator(model, args.batch_size, temperature=0.0, top_k=0,
                          compile_decode=not args.no_compile, cuda_graph=True)
        ac = torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        with ac:
            prepare_s = timed(gen.prepare)
        with ac:
            gen.generate(prompt, args.short_tokens)  # warm: any lazy work
        with torch.inference_mode(), ac:
            fresh = model(prompt)["logits"][:, -1]
            cache2 = model.new_kv_cache(args.batch_size)
            lengths = torch.zeros(args.batch_size, device="cuda", dtype=torch.int32)
            cached = model.forward_cached(prompt, cache2, lengths)
            agree = (fresh.float() - cached.float()).abs().max().item()
        with ac:
            short_s = timed(lambda: gen.generate(prompt, args.short_tokens))
        with ac:
            long_s = timed(lambda: gen.generate(prompt, args.long_tokens))
        per_token = (long_s - short_s) / (args.long_tokens - args.short_tokens)
        results["arms"][name] = {
            "params": model.num_parameters(),
            "prepare_seconds": prepare_s,
            "graph_captured": gen.graph is not None,
            "cached_vs_fresh_last_position_max_abs_diff": agree,
            "cache_bytes": cache_bytes(gen.cache),
            "generate_short_seconds": short_s,
            "generate_long_seconds": long_s,
            "per_token_decode_seconds": per_token,
        }
        print(name, json.dumps(results["arms"][name]))
        del model, gen, cache2
        torch.cuda.empty_cache()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
