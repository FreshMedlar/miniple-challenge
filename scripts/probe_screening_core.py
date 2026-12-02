#!/usr/bin/env python3
"""P2/P3 equivalence probe for the fused screening core (docs/OPTIMIZATION_3090.md).

P2 (forward) and P3 (backward) of the 3090 plan need numbers, not a judgement
call: this script compares two backends of ``screening_fused.screening_core``
on the same inputs and applies the plan's gates.

  --backend triton   compare the Triton kernels against the reference path
                     (needs CUDA + triton; this is the real P2/P3 probe)
  --self-check       compare the autograd Function against the materialized
                     eager core on CPU; validates the harness itself, not the
                     kernels

Reported metrics
  forward   max |A_a - A_b|, and the plan's relative max absolute error
            (max|dA| / max|A|); gate: <= 1e-5
  backward  per-input relative error of the gradients; gate: <= 1e-4
  determinism  a repeat run must be bitwise identical (P3's second gate)
  flips     count of threshold decisions (c > 0) that change sign when the
            input dots are rounded to the backend's precision

The flip count is a proxy, and the script says so: the kernel keeps c in
registers and does not export it, so the count is computed from the reference
formula with TF32/bf16-rounded inputs (10/8 explicit mantissa bits). It bounds
the boundary risk the plan asks to report; it is not a counter inside the
kernel. Exit codes: 0 pass, 1 failure/environment, 3 investigate (flips),
4 gate not met.

Example (on the rented 3090, after P1):

  python scripts/probe_screening_core.py --backend triton --device cuda \\
    --json scaling/runs/timing/full-screening-p2p3/probe.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from screening_fused import screening_core  # noqa: E402

FORWARD_TOL = 1e-5
BACKWARD_TOL = 1e-4


def make_inputs(b: int, h: int, t: int, dk: int, dv: int, seed: int, device: str):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    q = torch.nn.functional.normalize(torch.randn(b, h, t, dk, generator=gen), dim=-1)
    k = torch.nn.functional.normalize(torch.randn(b, h, t, dk, generator=gen), dim=-1)
    v = torch.nn.functional.normalize(torch.randn(b, h, t, dv, generator=gen), dim=-1)
    # r >= 1 and w > 1 keep the probe inside the model's valid region.
    r = torch.linspace(1.5, 4.0, h)
    w = torch.linspace(max(2.0, t / 8), t, h)
    return [x.to(device) for x in (q, k, v, r, w)]


def eager_core(q, k, v, r, w):
    """Materialized formulation of the eager branch (mirrors screening.py)."""
    b, h, t, _ = q.shape
    sim = torch.einsum("bhtd,bhsd->bhts", q, k)
    screened = 1.0 - r.view(1, h, 1, 1) * (1.0 - sim)
    attn = screened.relu().square()
    pos = torch.arange(t, device=q.device)
    d = pos[None, :] - pos[:, None]
    w4 = w.view(1, h, 1, 1)
    within = (d <= 0) & (d > -w4)
    soft = torch.where(within, 0.5 * (torch.cos(math.pi * d / w4) + 1.0),
                       torch.zeros((), device=q.device, dtype=torch.float32))
    return torch.einsum("bhts,bhsd->bhtd", attn * soft.view(1, h, t, t), v)


def run_eager(inputs, device, da):
    """Forward and gradients of the materialized eager core (CPU self-check)."""
    q, k, v, r, w = [x.detach().clone().to(device).requires_grad_(True) for x in inputs]
    a = eager_core(q, k, v, r, w)
    if da is not None:
        (a * da).sum().backward()
    return a.detach(), [x.grad for x in (q, k, v, r, w)]


def run_core(inputs, backend, device, da):
    q, k, v, r, w = [x.detach().clone().to(device).requires_grad_(True) for x in inputs]
    a = screening_core(q, k, v, r, w, backend=backend)
    if da is not None:
        (a * da).sum().backward()
        grads = [x.grad for x in (q, k, v, r, w)]
    else:
        grads = [None] * 5
    return a.detach(), grads


def rel_error(a, b):
    """max|a-b| / max|a|, the plan's relative max absolute error."""
    denom = a.abs().max().item()
    diff = (a - b).abs().max().item()
    return diff, (diff / denom if denom else diff)


def _mantissa_mask_bits(dtype_name: str) -> int:
    # TF32 keeps 10 explicit mantissa bits, bf16 keeps 7; fp32 keeps 23.
    return {"tf32": 13, "bf16": 16, "fp32": 0}[dtype_name]


def _round_mantissa(x: torch.Tensor, drop_bits: int) -> torch.Tensor:
    if drop_bits == 0:
        return x
    xi = x.view(torch.int32)
    half = 1 << (drop_bits - 1)
    mask = ~((1 << drop_bits) - 1)
    return ((xi + half) & mask).view(torch.float32)


def count_flips(inputs, precision: str):
    """Threshold decisions that flip when the dots are rounded to `precision`."""
    q, k, _, r, w = [x.float() for x in inputs]
    b, h, t, _ = q.shape
    drop = _mantissa_mask_bits(precision)
    sim_fp32 = torch.einsum("bhtd,bhsd->bhts", q, k)
    sim_lo = torch.einsum("bhtd,bhsd->bhts", _round_mantissa(q, drop),
                          _round_mantissa(k, drop))
    r4 = r.view(1, h, 1, 1)
    c_fp32 = 1.0 - r4 * (1.0 - sim_fp32)
    c_lo = 1.0 - r4 * (1.0 - sim_lo)
    pos = torch.arange(t, device=q.device)
    d = pos[None, :] - pos[:, None]
    within = ((d <= 0) & (d > -w.view(1, h, 1, 1))).expand(b, h, t, t)
    flip = (c_fp32 > 0) != (c_lo > 0)
    return {
        "precision": precision,
        "flips_all_positions": int(flip.sum().item()),
        "flips_in_band": int((flip & within).sum().item()),
        "in_band_positions": int(within.sum().item()),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", default="triton", choices=["triton", "torch"])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--shape", default="1,2,512,16,64",
                    help="b,h,t,dk,dv (default matches one micro-batch head pair)")
    ap.add_argument("--full", action="store_true",
                    help="use the full preset core shape h=8,t=2048,dk=16,dv=64 at b=1")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--precision", default="tf32", choices=["tf32", "bf16", "fp32"],
                    help="precision emulated by the flip probe (tf32 on the 3090)")
    ap.add_argument("--self-check", action="store_true",
                    help="compare the autograd Function against the eager core")
    ap.add_argument("--forward-tol", type=float, default=FORWARD_TOL)
    ap.add_argument("--backward-tol", type=float, default=BACKWARD_TOL)
    ap.add_argument("--json", type=Path, default=None, help="write the record here")
    args = ap.parse_args()

    if args.full:
        b, h, t, dk, dv = 1, 8, 2048, 16, 64
    else:
        b, h, t, dk, dv = (int(x) for x in args.shape.split(","))
    if args.self_check:
        args.backend = "torch"

    inputs = make_inputs(b, h, t, dk, dv, args.seed, args.device)
    gen = torch.Generator(device="cpu").manual_seed(args.seed + 1)
    da = torch.randn(b, h, t, dv, generator=gen).to(args.device)

    record = {
        "probe": "P2/P3 screening core equivalence",
        "shape": {"b": b, "h": h, "t": t, "dk": dk, "dv": dv},
        "device": args.device,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "torch": torch.__version__,
        "seed": args.seed,
        "backend_b": args.backend,
        "self_check": args.self_check,
    }
    print(f"device={args.device} backend_b={args.backend} "
          f"shape b{b} h{h} t{t} dk{dk} dv{dv}")

    try:
        a_ref, g_ref = run_core(inputs, "torch", args.device, da)
        if args.self_check:
            # Validate the harness itself: autograd Function vs eager math.
            a_b, g_b = run_eager(inputs, args.device, da)
        else:
            a_b, g_b = run_core(inputs, args.backend, args.device, da)
    except Exception as exc:  # noqa: BLE001 - report, do not mask
        record["status"] = "error"
        record["error"] = f"{type(exc).__name__}: {exc}"
        print(f"FAILED: {record['error']}", file=sys.stderr)
        if args.json:
            args.json.parent.mkdir(parents=True, exist_ok=True)
            args.json.write_text(json.dumps(record, indent=2) + "\n")
        return 1

    max_abs, max_rel = rel_error(a_ref, a_b)
    record["forward"] = {"max_abs_err": max_abs, "rel_err": max_rel,
                         "max_abs_value": a_ref.abs().max().item()}
    print(f"forward   max|dA|={max_abs:.3e}  relative={max_rel:.3e}  "
          f"(gate <= {args.forward_tol:g})")

    fwd_ok = max_rel <= args.forward_tol
    bwd_ok = True
    if g_b is not None:
        names = ["dq", "dk", "dv", "dr", "dw"]
        per = {}
        for name, ga, gb in zip(names, g_ref, g_b):
            _, rel = rel_error(ga, gb)
            per[name] = rel
            print(f"backward  {name:<3} relative={rel:.3e}")
        worst = max(per.values())
        bwd_ok = worst <= args.backward_tol
        record["backward"] = {"rel_err": per, "worst": worst,
                              "tolerance": args.backward_tol}
        if not bwd_ok:
            print(f"backward  gate <= {args.backward_tol:g} FAILED (worst {worst:.3e})")

    # Determinism: the plan's "bitwise-identical repeat run".
    if not args.self_check:
        a_again, _ = run_core(inputs, args.backend, args.device, None)
        a_once, _ = run_core(inputs, args.backend, args.device, None)
        det = bool(torch.equal(a_once, a_again))
        record["deterministic"] = det
        print(f"repeat    bitwise identical: {det}")

    flips = count_flips(inputs, args.precision)
    record["flips"] = flips
    record["flips"]["note"] = ("proxy: reference formula with mantissa-rounded "
                               "inputs; the kernel does not export c")
    print(f"flips     {args.precision}: all={flips['flips_all_positions']} "
          f"in_band={flips['flips_in_band']} of {flips['in_band_positions']}")

    passed = fwd_ok and bwd_ok and record.get("deterministic", True)
    if args.self_check:
        # Flips are a property of the emulated precision, not of the harness;
        # they are informational here and gating in a real P2/P3 run.
        record["status"] = "pass" if passed else "gate_failed"
    else:
        record["status"] = ("pass" if passed and flips["flips_all_positions"] == 0
                            else "investigate" if passed else "gate_failed")
    record["gates"] = {"forward": fwd_ok, "backward": bwd_ok,
                       "deterministic": record.get("deterministic", None)}
    print(f"STATUS: {record['status']}")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(record, indent=2) + "\n")
        print(f"record: {args.json}")

    if not passed:
        return 4
    if args.self_check:
        return 0
    return 3 if flips["flips_all_positions"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
