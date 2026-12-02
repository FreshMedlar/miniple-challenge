"""Fused screening-attention core (Track-A performance candidate; 3090 plan).

Implements the quadratic core of ``screening.ScreeningAttention`` — bounded
cosine similarity, content threshold, ReLU-squared relevance, learned window,
and the unnormalized value aggregation — in a form that can run without
materializing any ``[B, H, T, T]`` tensor. See ``docs/OPTIMIZATION_3090.md``
for the design, evidence, and phase gates.

Contents
--------
- ``screening_core_reference`` / ``screening_core_backward_reference``: a
  tile-decomposed, deterministic pure-PyTorch forward and a hand-derived
  backward. This is the executable specification of the kernel math, runs on
  CPU, and is what the CPU tests validate against the eager implementation.
- ``ScreeningCoreFunction``: a ``torch.autograd.Function`` that saves only
  O(B·T·d) tensors (q̂, k̂, v̂, r, w) and recomputes the relevance tiles in
  the backward pass, FlashAttention-style — except no online softmax
  statistics are needed because the aggregation is an unnormalized sum.
- Triton kernels (forward, backward-dq, backward-dkv) with no atomics: dk/dv
  are computed by key-block-owned programs that loop their query band, and
  the per-head scalar gradients (dr, dw) are per-block partials reduced with
  ``torch.sum`` so evaluation stays bitwise reproducible, preserving the
  determinism constraint documented in ``screening.py``.

Status (2026-12-01): the Triton path is WRITTEN BUT NOT YET EXECUTED on any
GPU — no GPU was available for it; the default backend is therefore
``"torch"`` (the tile reference: correct everywhere, not fast). Selecting
``triton`` requires CUDA + Triton and is gated behind explicit opt-in
(env ``SCREENING_CORE_BACKEND=triton`` or the backend argument), so nothing
changes for existing runs. Equivalence on GPU is phase P2/P3 of the plan and
must be recorded before the triton backend is used for any reported result.

Numerical policy (mirrors the eager core):
- inputs are already l2-normalized/MiPE-rotated FP32 tensors produced under
  autocast-disabled in ``screening.py``; this module asserts FP32 and does
  not renormalize;
- the threshold decision ``c > 0`` is made in FP32 registers in both the
  reference and the kernels;
- ``tl.dot`` uses ``input_precision="tf32"`` on Ampere+ (the eager einsums
  already run TF32 there because both trainers set
  ``float32_matmul_precision("high")``) and ``"ieee"`` elsewhere (RDNA2),
  selected once per process;
- everything accumulates in FP32.
"""
from __future__ import annotations

import math
import os

import torch

# Tile sizes shared by the reference and the kernels (plan §2.6). BLOCK_M and
# BLOCK_N may be overridden per call for tests; DK/DV come from the tensors.
BLOCK_M = 64
BLOCK_N = 64

_BACKEND = os.environ.get("SCREENING_CORE_BACKEND", "torch")


# ---------------------------------------------------------------------------
# Tile-decomposed reference (executable spec; CPU-friendly; deterministic)
# ---------------------------------------------------------------------------

def _band_start(m0: int, w: float, block_n: int) -> int:
    """First key block that can contain an in-band key for rows >= m0.

    In-band keys satisfy s > t - w >= m0 - w, so floor(m0 - w) is a safe
    (conservative) lower bound; it is aligned down to the key-block grid.
    """
    start = max(0, m0 - int(math.ceil(w)))
    return (start // block_n) * block_n


def screening_core_reference(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
    r: torch.Tensor, w: torch.Tensor,
    block_m: int = BLOCK_M, block_n: int = BLOCK_N,
) -> torch.Tensor:
    """Forward core: A_t = sum_s relu(1 - r(1 - sim_ts))^2 * m_ts * v_s.

    q, k: [B, H, T, DK]; v: [B, H, T, DV]; r, w: [H]. All FP32. Returns
    A: [B, H, T, DV]. Deterministic (fixed loop order, no atomics).
    """
    b_sz, h_sz, t_sz, dk = q.shape
    dv = v.shape[-1]
    _check_core_inputs(q, k, v, r, w)
    a_out = torch.zeros(b_sz, h_sz, t_sz, dv, dtype=torch.float32, device=q.device)
    for b in range(b_sz):
        for h in range(h_sz):
            r_h = float(r[h])
            w_h = float(w[h])
            qh, kh, vh = q[b, h], k[b, h], v[b, h]
            for m0 in range(0, t_sz, block_m):
                m1 = min(m0 + block_m, t_sz)
                s0 = _band_start(m0, w_h, block_n)
                q_blk = qh[m0:m1]                                  # [bm, DK]
                k_blk = kh[s0:m1]                                  # [bn, DK]
                v_blk = vh[s0:m1]                                  # [bn, DV]
                sim = q_blk @ k_blk.t()                            # [bm, bn]
                c = 1.0 - r_h * (1.0 - sim)
                u = torch.relu(c).square()
                dist = (torch.arange(m0, m1, device=q.device, dtype=torch.float32)[:, None]
                        - torch.arange(s0, m1, device=q.device, dtype=torch.float32)[None, :])
                in_band = (dist >= 0.0) & (dist < w_h)
                m_win = torch.where(
                    in_band, 0.5 * (torch.cos(math.pi * dist / w_h) + 1.0),
                    torch.zeros((), device=q.device, dtype=torch.float32))
                a_out[b, h, m0:m1] = (u * m_win) @ v_blk
    return a_out


def screening_core_backward_reference(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, d_a: torch.Tensor,
    r: torch.Tensor, w: torch.Tensor,
    block_m: int = BLOCK_M, block_n: int = BLOCK_N,
):
    """Hand-derived backward of the core (spec for the Triton bwd kernels).

    Given dA (gradient of the TanhNorm/gate epilogue w.r.t. A), returns
    (dq, dk, dv, dr, dw) with dq/dk/dv shaped like q/k/v and dr/dw shaped [H].
    Zero outside the window band and wherever relu(c) == 0, matching the
    subgradients autograd uses for the eager path. Deterministic.
    """
    b_sz, h_sz, t_sz, dk = q.shape
    dv = v.shape[-1]
    _check_core_inputs(q, k, v, r, w)
    if d_a.shape != v.shape or d_a.dtype != torch.float32:
        raise ValueError("dA must be FP32 with the shape of v")
    dq = torch.zeros_like(q)
    dk = torch.zeros_like(k)
    dv = torch.zeros_like(v)
    dr = torch.zeros(h_sz, dtype=torch.float32, device=q.device)
    dw = torch.zeros(h_sz, dtype=torch.float32, device=q.device)
    for b in range(b_sz):
        for h in range(h_sz):
            r_h = float(r[h])
            w_h = float(w[h])
            qh, kh, vh, dah = q[b, h], k[b, h], v[b, h], d_a[b, h]
            for m0 in range(0, t_sz, block_m):
                m1 = min(m0 + block_m, t_sz)
                s0 = _band_start(m0, w_h, block_n)
                q_blk, k_blk, v_blk = qh[m0:m1], kh[s0:m1], vh[s0:m1]
                da_blk = dah[m0:m1]                               # [bm, DV]
                sim = q_blk @ k_blk.t()                           # [bm, bn]
                c = 1.0 - r_h * (1.0 - sim)
                relu_c = torch.relu(c)
                u = relu_c.square()
                dist = (torch.arange(m0, m1, device=q.device, dtype=torch.float32)[:, None]
                        - torch.arange(s0, m1, device=q.device, dtype=torch.float32)[None, :])
                in_band = (dist >= 0.0) & (dist < w_h)
                m_win = torch.where(
                    in_band, 0.5 * (torch.cos(math.pi * dist / w_h) + 1.0),
                    torch.zeros((), device=q.device, dtype=torch.float32))
                attn = u * m_win
                da = da_blk @ v_blk.t()                           # [bm, bn]
                du = da * m_win
                dsim = du * 2.0 * relu_c * r_h
                dv[b, h, s0:m1] += attn.t() @ da_blk
                dq[b, h, m0:m1] += dsim @ k_blk
                dk[b, h, s0:m1] += dsim.t() @ q_blk
                dr[h] += float(torch.sum(du * 2.0 * relu_c * (-(1.0 - sim))))
                dmdw = torch.where(
                    in_band,
                    0.5 * math.pi * dist * torch.sin(math.pi * dist / w_h) / (w_h * w_h),
                    torch.zeros((), device=q.device, dtype=torch.float32))
                dw[h] += float(torch.sum(da * u * dmdw))
    return dq, dk, dv, dr, dw


def _check_core_inputs(q, k, v, r, w) -> None:
    if q.dim() != 4 or k.shape != q.shape or v.shape[:3] != q.shape[:3]:
        raise ValueError("q/k must be [B,H,T,DK] and v [B,H,T,DV] with matching B,H,T")
    for name, t_ in (("q", q), ("k", k), ("v", v), ("r", r), ("w", w)):
        if t_.dtype != torch.float32:
            raise ValueError(f"screening core requires FP32 inputs, got {t_.dtype} for {name}")
    if r.shape != (q.shape[1],) or w.shape != (q.shape[1],):
        raise ValueError("r and w must be [H]")


# ---------------------------------------------------------------------------
# Autograd function (saves nothing quadratic)
# ---------------------------------------------------------------------------

class ScreeningCoreFunction(torch.autograd.Function):
    """Fused core with a hand-written backward; forward/backward dispatch to
    the tile reference (backend "torch") or the Triton kernels ("triton")."""

    @staticmethod
    def forward(ctx, q, k, v, r, w, backend, block_m, block_n):
        _check_core_inputs(q, k, v, r, w)
        q, k, v = (t_.contiguous() for t_ in (q, k, v))
        ctx.save_for_backward(q, k, v, r, w)
        ctx.backend, ctx.block_m, ctx.block_n = backend, block_m, block_n
        if backend == "triton":
            return _triton_forward(q, k, v, r, w, block_m, block_n)
        if backend != "torch":
            raise ValueError(f"unknown screening core backend: {backend}")
        return screening_core_reference(q, k, v, r, w, block_m, block_n)

    @staticmethod
    def backward(ctx, d_a):
        q, k, v, r, w = ctx.saved_tensors
        if ctx.backend == "triton":
            dq, dk, dv, dr, dw = _triton_backward(q, k, v, d_a, r, w,
                                                  ctx.block_m, ctx.block_n)
        else:
            dq, dk, dv, dr, dw = screening_core_backward_reference(
                q, k, v, d_a.contiguous(), r, w, ctx.block_m, ctx.block_n)
        return dq, dk, dv, dr, dw, None, None, None


def screening_core(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
    r: torch.Tensor, w: torch.Tensor,
    backend: str | None = None, block_m: int = BLOCK_M, block_n: int = BLOCK_N,
) -> torch.Tensor:
    """Entry point used by ``screening.ScreeningAttention``.

    Backend defaults to the module default ("torch" unless
    SCREENING_CORE_BACKEND is set). "triton" requires CUDA + Triton and is
    only meaningful after the P2/P3 equivalence gates of the 3090 plan.
    """
    backend = backend or _BACKEND
    if backend == "triton" and not (q.is_cuda and _HAS_TRITON):
        raise RuntimeError(
            "triton screening backend requires CUDA and the triton package")
    return ScreeningCoreFunction.apply(q, k, v, r, w, backend, block_m, block_n)


# ---------------------------------------------------------------------------
# Triton kernels (written for the 3090 plan; NOT yet executed on any GPU)
# ---------------------------------------------------------------------------

try:  # pragma: no cover - exercised only on machines with Triton installed
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except ImportError:  # pragma: no cover
    _HAS_TRITON = False

if _HAS_TRITON:  # pragma: no cover - GPU-only code, see plan phases P2/P3

    _PI = 3.141592653589793

    @triton.jit
    def _screening_fwd_kernel(Q, K, V, A, R, W, T, H,
                              stride_qbh, stride_qt,
                              stride_vbh, stride_vt,
                              stride_abh, stride_at,
                              BM: tl.constexpr, BN: tl.constexpr,
                              DK: tl.constexpr, DV: tl.constexpr,
                              PREC: tl.constexpr, PI: tl.constexpr):
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        h = pid_bh % H
        r = tl.load(R + h)
        w = tl.load(W + h)
        m0 = pid_m * BM
        m_end = tl.minimum(m0 + BM, T)
        offs_m = m0 + tl.arange(0, BM)
        offs_dk = tl.arange(0, DK)
        offs_dv = tl.arange(0, DV)
        mask_m = offs_m < T
        q = tl.load(Q + pid_bh * stride_qbh + offs_m[:, None] * stride_qt
                    + offs_dk[None, :], mask=mask_m[:, None], other=0.0)
        acc = tl.zeros((BM, DV), dtype=tl.float32)
        n0 = tl.maximum(m0 - w, 0.0).to(tl.int32)
        n0 = (n0 // BN) * BN
        for n_start in tl.range(n0, m_end, BN):
            offs_n = n_start + tl.arange(0, BN)
            mask_n = offs_n < m_end  # causal: keys s <= t < m_end
            k = tl.load(K + pid_bh * stride_qbh + offs_n[:, None] * stride_qt
                        + offs_dk[None, :], mask=mask_n[:, None], other=0.0)
            v = tl.load(V + pid_bh * stride_vbh + offs_n[:, None] * stride_vt
                        + offs_dv[None, :], mask=mask_n[:, None], other=0.0)
            sim = tl.dot(q, tl.trans(k), input_precision=PREC)
            c = 1.0 - r * (1.0 - sim)
            u = tl.where(c > 0.0, c * c, 0.0)
            dist = (offs_m[:, None] - offs_n[None, :]).to(tl.float32)
            in_band = (dist >= 0.0) & (dist < w)
            m_win = tl.where(in_band, 0.5 * (tl.cos(PI * dist / w) + 1.0), 0.0)
            acc += tl.dot(u * m_win, v, input_precision=PREC)
        tl.store(A + pid_bh * stride_abh + offs_m[:, None] * stride_at
                 + offs_dv[None, :], acc, mask=mask_m[:, None])

    @triton.jit
    def _screening_bwd_dq_kernel(Q, K, V, DA, DQ, R, W, T, H,
                                 stride_qbh, stride_qt,
                                 stride_vbh, stride_vt,
                                 stride_dqbh, stride_dqt,
                                 BM: tl.constexpr, BN: tl.constexpr,
                                 DK: tl.constexpr, DV: tl.constexpr,
                                 PREC: tl.constexpr, PI: tl.constexpr):
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        h = pid_bh % H
        r = tl.load(R + h)
        w = tl.load(W + h)
        m0 = pid_m * BM
        m_end = tl.minimum(m0 + BM, T)
        offs_m = m0 + tl.arange(0, BM)
        offs_dk = tl.arange(0, DK)
        offs_dv = tl.arange(0, DV)
        mask_m = offs_m < T
        q = tl.load(Q + pid_bh * stride_qbh + offs_m[:, None] * stride_qt
                    + offs_dk[None, :], mask=mask_m[:, None], other=0.0)
        da_full = tl.load(DA + pid_bh * stride_vbh + offs_m[:, None] * stride_vt
                          + offs_dv[None, :], mask=mask_m[:, None], other=0.0)
        dq = tl.zeros((BM, DK), dtype=tl.float32)
        n0 = tl.maximum(m0 - w, 0.0).to(tl.int32)
        n0 = (n0 // BN) * BN
        for n_start in tl.range(n0, m_end, BN):
            offs_n = n_start + tl.arange(0, BN)
            mask_n = offs_n < m_end
            k = tl.load(K + pid_bh * stride_qbh + offs_n[:, None] * stride_qt
                        + offs_dk[None, :], mask=mask_n[:, None], other=0.0)
            v = tl.load(V + pid_bh * stride_vbh + offs_n[:, None] * stride_vt
                        + offs_dv[None, :], mask=mask_n[:, None], other=0.0)
            sim = tl.dot(q, tl.trans(k), input_precision=PREC)
            c = 1.0 - r * (1.0 - sim)
            relu_c = tl.where(c > 0.0, c, 0.0)
            dist = (offs_m[:, None] - offs_n[None, :]).to(tl.float32)
            in_band = (dist >= 0.0) & (dist < w)
            m_win = tl.where(in_band, 0.5 * (tl.cos(PI * dist / w) + 1.0), 0.0)
            da = tl.dot(da_full, tl.trans(v), input_precision=PREC)
            dsim = (da * m_win) * 2.0 * relu_c * r
            dq += tl.dot(dsim, k, input_precision=PREC)
        tl.store(DQ + pid_bh * stride_dqbh + offs_m[:, None] * stride_dqt
                 + offs_dk[None, :], dq, mask=mask_m[:, None])

    @triton.jit
    def _screening_bwd_dkv_kernel(Q, K, V, DA, DK_, DV_, R, W, DR, DW, T, H, BH,
                                  stride_qbh, stride_qt,
                                  stride_vbh, stride_vt,
                                  stride_dkbh, stride_dkt,
                                  stride_dvbh, stride_dvt,
                                  BM: tl.constexpr, BN: tl.constexpr,
                                  DK: tl.constexpr, DV: tl.constexpr,
                                  PREC: tl.constexpr, PI: tl.constexpr):
        # Each program owns one key block and loops its query band in a fixed
        # order: no atomics, bitwise-reproducible dk/dv and scalar partials.
        pid_n = tl.program_id(0)
        pid_bh = tl.program_id(1)
        h = pid_bh % H
        r = tl.load(R + h)
        w = tl.load(W + h)
        n0 = pid_n * BN
        offs_n = n0 + tl.arange(0, BN)
        offs_dk = tl.arange(0, DK)
        offs_dv = tl.arange(0, DV)
        mask_n = offs_n < T
        k = tl.load(K + pid_bh * stride_qbh + offs_n[:, None] * stride_qt
                    + offs_dk[None, :], mask=mask_n[:, None], other=0.0)
        v = tl.load(V + pid_bh * stride_vbh + offs_n[:, None] * stride_vt
                    + offs_dv[None, :], mask=mask_n[:, None], other=0.0)
        dk = tl.zeros((BN, DK), dtype=tl.float32)
        dv = tl.zeros((BN, DV), dtype=tl.float32)
        dr_part = tl.zeros((), dtype=tl.float32)
        dw_part = tl.zeros((), dtype=tl.float32)
        # Query band: t in [s, s + w), block-aligned at the bottom.
        q_lo = (n0 // BM) * BM
        q_hi = tl.minimum(n0 + BN + w.to(tl.int32), T)
        for q_start in tl.range(q_lo, q_hi, BM):
            offs_m = q_start + tl.arange(0, BM)
            mask_m = offs_m < T
            q = tl.load(Q + pid_bh * stride_qbh + offs_m[:, None] * stride_qt
                        + offs_dk[None, :], mask=mask_m[:, None], other=0.0)
            da_full = tl.load(DA + pid_bh * stride_vbh + offs_m[:, None] * stride_vt
                               + offs_dv[None, :], mask=mask_m[:, None], other=0.0)
            sim = tl.dot(q, tl.trans(k), input_precision=PREC)
            c = 1.0 - r * (1.0 - sim)
            relu_c = tl.where(c > 0.0, c, 0.0)
            u = relu_c * relu_c
            dist = (offs_m[:, None] - offs_n[None, :]).to(tl.float32)
            in_band = (dist >= 0.0) & (dist < w)
            m_win = tl.where(in_band, 0.5 * (tl.cos(PI * dist / w) + 1.0), 0.0)
            attn = u * m_win
            da = tl.dot(da_full, tl.trans(v), input_precision=PREC)
            du = da * m_win
            dsim = du * 2.0 * relu_c * r
            dv += tl.dot(tl.trans(attn), da_full, input_precision=PREC)
            dk += tl.dot(tl.trans(dsim), q, input_precision=PREC)
            dr_part += tl.sum(du * 2.0 * relu_c * (-(1.0 - sim)))
            dmdw = tl.where(in_band,
                            0.5 * PI * dist * tl.sin(PI * dist / w) / (w * w),
                            0.0)
            dw_part += tl.sum(da * u * dmdw)
        tl.store(DK_ + pid_bh * stride_dkbh + offs_n[:, None] * stride_dkt
                 + offs_dk[None, :], dk, mask=mask_n[:, None])
        tl.store(DV_ + pid_bh * stride_dvbh + offs_n[:, None] * stride_dvt
                 + offs_dv[None, :], dv, mask=mask_n[:, None])
        tl.store(DR + pid_n * BH + pid_bh, dr_part)
        tl.store(DW + pid_n * BH + pid_bh, dw_part)

    def _dot_precision() -> str:
        # tf32 on Ampere+ (matches the eager einsums under
        # float32_matmul_precision("high")); ieee elsewhere (RDNA2).
        if torch.version.hip is None:
            try:
                major, _ = torch.cuda.get_device_capability(0)
                return "tf32" if major >= 8 else "ieee"
            except Exception:
                return "ieee"
        return "ieee"

    def _triton_forward(q, k, v, r, w, block_m, block_n):
        b_sz, h_sz, t_sz, dk = q.shape
        dv = v.shape[-1]
        q3 = q.view(b_sz * h_sz, t_sz, dk)
        k3 = k.view(b_sz * h_sz, t_sz, dk)
        v3 = v.view(b_sz * h_sz, t_sz, dv)
        a3 = torch.empty(b_sz * h_sz, t_sz, dv, dtype=torch.float32, device=q.device)
        prec = _dot_precision()
        grid = (triton.cdiv(t_sz, block_m), b_sz * h_sz)
        _screening_fwd_kernel[grid](
            q3, k3, v3, a3, r, w, t_sz, h_sz,
            q3.stride(0), q3.stride(1), v3.stride(0), v3.stride(1),
            a3.stride(0), a3.stride(1),
            BM=block_m, BN=block_n, DK=dk, DV=dv, PREC=prec, PI=_PI)
        return a3.view(b_sz, h_sz, t_sz, dv)

    def _triton_backward(q, k, v, d_a, r, w, block_m, block_n):
        b_sz, h_sz, t_sz, dk = q.shape
        dv = v.shape[-1]
        bh = b_sz * h_sz
        q3 = q.view(bh, t_sz, dk)
        k3 = k.view(bh, t_sz, dk)
        v3 = v.view(bh, t_sz, dv)
        da3 = d_a.contiguous().view(bh, t_sz, dv)
        dq3 = torch.empty(bh, t_sz, dk, dtype=torch.float32, device=q.device)
        dk3 = torch.empty(bh, t_sz, dk, dtype=torch.float32, device=q.device)
        dv3 = torch.empty(bh, t_sz, dv, dtype=torch.float32, device=q.device)
        prec = _dot_precision()
        n_blocks = triton.cdiv(t_sz, block_n)
        dr_part = torch.empty(n_blocks, bh, dtype=torch.float32, device=q.device)
        dw_part = torch.empty(n_blocks, bh, dtype=torch.float32, device=q.device)
        grid_q = (triton.cdiv(t_sz, block_m), bh)
        _screening_bwd_dq_kernel[grid_q](
            q3, k3, v3, da3, dq3, r, w, t_sz, h_sz,
            q3.stride(0), q3.stride(1), v3.stride(0), v3.stride(1),
            dq3.stride(0), dq3.stride(1),
            BM=block_m, BN=block_n, DK=dk, DV=dv, PREC=prec, PI=_PI)
        grid_n = (n_blocks, bh)
        _screening_bwd_dkv_kernel[grid_n](
            q3, k3, v3, da3, dk3, dv3, r, w, dr_part, dw_part, t_sz, h_sz, bh,
            q3.stride(0), q3.stride(1), v3.stride(0), v3.stride(1),
            dk3.stride(0), dk3.stride(1), dv3.stride(0), dv3.stride(1),
            BM=block_m, BN=block_n, DK=dk, DV=dv, PREC=prec, PI=_PI)
        dr = dr_part.view(n_blocks, b_sz, h_sz).sum(dim=(0, 1))
        dw = dw_part.view(n_blocks, b_sz, h_sz).sum(dim=(0, 1))
        return (dq3.view(b_sz, h_sz, t_sz, dk), dk3.view(b_sz, h_sz, t_sz, dk),
                dv3.view(b_sz, h_sz, t_sz, dv), dr, dw)
