"""Screening attention for the MiniPLE model (Multiscreen, Track-A candidate).

Replaces softmax GQA attention with the "screening" mechanism of Nakanishi,
*Screening Is Enough* (arXiv:2604.01178): bounded query/key cosine similarity,
an explicit content threshold, ReLU-squared relevance, aggressively normalized
values, a per-head learned distance window, and a gated output. Ported in plain
PyTorch from the lucidrains reference implementation (commit 1ee6aa4, v0.2.0,
MIT) and cross-checked against the local pure-PyTorch reproduction
``~/Projects/multiscreen-pytorch`` (commit 1dfb8f3). No new dependencies.

Design constraints encoded here:

- Causal, per-row independent, and a pure function of the layer input: no
  carried state, no cross-batch interaction, deterministic evaluation.
- The similarity/threshold/window core runs in FP32 with autocast disabled:
  threshold decisions must not
  flip with BF16 rounding, and the scored path must behave identically in
  training and the frozen BF16 evaluation.
- Plain ReLU-squared relevance (no SUGAR B-SiLU straight-through estimator):
  the training and evaluation paths stay the same function.
- Positional handling is MiPE — a window-adaptive rotation of the first two
  key/query coordinates. Local layers start with the recipe's local_window
  (gamma > 0); global layers start at max_seq_len, where gamma = 0 and MiPE is
  the identity, preserving the baseline's global NoPE design.
- Cached decoding (``forward(x, kv_cache=..., cache_lengths=...)``) stores the
  L2-normalized, MiPE-rotated keys and the normalized values in FP32, because
  the threshold decisions must not round, and applies the learned window as a
  hard mask over the stored positions. Out-of-window weights are exactly zero
  (the window is a cosine that reaches zero at ``d = -w``), so attending to the
  whole dense cache and masking is the same function as the windowed training
  path; ``inference.KVGenerator`` drives it. Training and the frozen validation
  still use the fresh-window ``forward``, which is unchanged.
- Optional fused core (``MiniPLEConfig.screening_fused``, see
  ``screening_fused.py`` and docs/OPTIMIZATION_3090.md): the same function
  computed without materializing ``[B,H,T,T]`` tensors. Opt-in; the eager
  branch in ``forward`` remains the auditable reference implementation.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from screening_fused import screening_core


# Query rows per block in the cached path: bounds the transient [B, H, t, S]
# score tile during chunked prefill. Decode has t = 1, so it never loops.
_CACHE_QUERY_BLOCK = 128


def _l2norm(t: torch.Tensor) -> torch.Tensor:
    return F.normalize(t, p=2, dim=-1)


class ScreeningAttention(nn.Module):
    """One Multiscreen screening tile with the GQAAttention call signature.

    Per head h and query position t, over keys s <= t (paper eq. 16):

        sim = cos(q_t, k_s)                        # in [-1, 1]
        screened = 1 - r * (1 - sim)               # r = exp(log_r) + 1 >= 1
        attn = relu(screened) ** 2
        attn = attn * soft_window(distance)        # causal cosine window
        out_t = TanhNorm(attn @ V) * tanh(silu(gates_t))

    with l2-normalized queries, keys, and values, MiPE-rotated q/k, and a
    learned per-head output scale (0.5 * (cos(pi * d / w) + 1) window, d the
    key-to-query distance). ``to_out`` is zero-initialized by the model so the
    enabled model starts training from exactly the baseline function.
    """

    def __init__(self, cfg, is_local: bool):
        super().__init__()
        self.cfg = cfg
        self.is_local = is_local
        self.heads = cfg.n_heads
        self.dim_keys = cfg.screening_dim_keys
        self.dim_values = cfg.screening_dim_values
        self.window_threshold = float(cfg.max_seq_len)
        # Fused core (docs/OPTIMIZATION_3090.md): identical function, no
        # [B,H,T,T] materialization. Opt-in via MiniPLEConfig.screening_fused.
        self.fused = bool(cfg.screening_fused)

        self.norm = nn.RMSNorm(cfg.d_model, eps=cfg.rms_eps)

        inner = (self.dim_keys + self.dim_values) * self.heads
        # Queries and gates share one projection; keys and values share another
        # (reference layout; per-head widths dim_keys + dim_values).
        self.to_queries_gates = nn.Linear(cfg.d_model, inner, bias=False)
        self.to_keys_values = nn.Linear(cfg.d_model, inner, bias=False)
        self.to_out = nn.Linear(self.dim_values * self.heads, cfg.d_model, bias=False)

        # Learned per-head scalars. r = exp(log_r) + 1 (paper keeps r >= 1);
        # init r = 2. Head-wise output scale init 1/sqrt(heads * depth).
        self.log_inverse_acceptance_width = nn.Parameter(torch.zeros(self.heads))
        self.log_head_wise_scale = nn.Parameter(torch.full(
            (self.heads,), math.log(1.0 / math.sqrt(self.heads * cfg.n_layers))
        ))
        # Learned per-head window: soft causal mask reach and MiPE frequency.
        init_window = float(cfg.local_window if is_local else cfg.max_seq_len)
        self.log_window = nn.Parameter(torch.full((self.heads,), math.log(init_window)))

    def _mipe(self, q: torch.Tensor, k: torch.Tensor,
              positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Window-adaptive rotation of the first two coordinates (MiPE).

        gamma = 0.5 * (cos(pi * w / w_threshold) + 1) for w < w_threshold,
        else 0; freq = pi * gamma / w. At w >= w_threshold the rotation is the
        identity, so global layers (window initialized to max_seq_len) stay
        position-free like the baseline's NoPE globals.

        ``positions`` are **absolute** token positions, either ``[T]`` for a full
        fresh-window pass or ``[B, T]`` when rows enter a cache at different
        offsets. Absolute positions are why a cached key is rotated once, at
        insertion, rather than reconstructed later.
        """
        w = self.log_window  # [H] FP32 parameter
        gamma = torch.where(
            w < self.window_threshold,
            0.5 * (torch.cos(math.pi * w / self.window_threshold) + 1.0),
            torch.zeros_like(w),
        )
        freq = math.pi * gamma / w  # [H]
        pos = positions.to(torch.float32)
        angles = pos.unsqueeze(-1) * freq                # [..., T, H]
        cos = torch.cos(angles).transpose(-1, -2).unsqueeze(-1)  # [..., H, T, 1]
        sin = torch.sin(angles).transpose(-1, -2).unsqueeze(-1)  # [..., H, T, 1]
        if cos.dim() == 3:  # positions were [T]: add the batch axis
            cos, sin = cos.unsqueeze(0), sin.unsqueeze(0)

        def rotate(x: torch.Tensor) -> torch.Tensor:
            x0, x1 = x[..., :1], x[..., 1:2]
            rotated = torch.cat((x0 * cos - x1 * sin, x0 * sin + x1 * cos), dim=-1)
            return torch.cat((rotated, x[..., 2:]), dim=-1)

        return rotate(q), rotate(k)

    def allocate_cache(self, batch_size: int, device, dtype=None):
        """One FP32 key/value cache per block, shaped [B, H, max_seq_len, dim_*].

        FP32 regardless of the model dtype: the acceptance threshold decides on
        the similarity, so rounding a stored key can flip which keys survive.
        A dense cache with a distance mask is exact here because the learned
        window is a cosine that reaches zero, so out-of-window keys contribute
        nothing (see the module docstring).
        """
        keys = torch.zeros(batch_size, self.heads, self.cfg.max_seq_len, self.dim_keys,
                           device=device, dtype=torch.float32)
        values = torch.zeros(batch_size, self.heads, self.cfg.max_seq_len, self.dim_values,
                             device=device, dtype=torch.float32)
        return keys, values

    def forward(self, x: torch.Tensor, local_mask=None, kv_cache=None, cache_lengths=None) -> torch.Tensor:
        if kv_cache is not None:
            return self._forward_cached(x, kv_cache, cache_lengths)
        b, t, _ = x.shape
        h = self.norm(x)

        qg = self.to_queries_gates(h).view(
            b, t, self.heads, self.dim_keys + self.dim_values).transpose(1, 2)
        kv = self.to_keys_values(h).view(
            b, t, self.heads, self.dim_keys + self.dim_values).transpose(1, 2)
        queries, gates = qg[..., :self.dim_keys], qg[..., self.dim_keys:]
        keys, values = kv[..., :self.dim_keys], kv[..., self.dim_keys:]

        device_type = x.device.type
        with torch.autocast(device_type=device_type, enabled=False):
            q, k, v, g = (t_.float() for t_ in (queries, keys, values, gates))
            q, k, v = (_l2norm(t_) for t_ in (q, k, v))
            q, k = self._mipe(q, k, torch.arange(t, device=x.device, dtype=torch.float32))

            r = self.log_inverse_acceptance_width.exp() + 1.0  # [H]
            w = self.log_window.exp()  # [H]
            if self.fused:
                # Fused core: computes A = sum_s relu(1 - r(1 - sim))^2 *
                # window * v without materializing any [B,H,T,T] tensor, and
                # saves only q/k/v and the [H] scalars for backward. The
                # eager branch below is the auditable reference; both must
                # agree within the tolerance recorded in the experiment log.
                aggregated = screening_core(q, k, v, r, w)
            else:
                # Bounded similarity and trim-and-square relevance. relu_ is safe
                # in place: screened's own backward needs no pre-tensor, and the
                # ReLU gradient needs only its (surviving) output.
                sim = torch.einsum("bhtd,bhsd->bhts", q, k)
                screened = 1.0 - r.view(1, self.heads, 1, 1) * (1.0 - sim)
                attn = screened.relu_().square()

                # Causal cosine window over key-to-query distance d = s - t.
                pos = torch.arange(t, device=x.device)
                d = pos[None, :] - pos[:, None]  # [T, T]: > 0 future, <= 0 past
                w4 = w.view(1, self.heads, 1, 1)
                within = (d <= 0) & (d > -w4)
                soft = torch.where(
                    within, 0.5 * (torch.cos(math.pi * d / w4) + 1.0),
                    torch.zeros((), device=x.device, dtype=torch.float32),
                )
                attn = attn * soft.view(1, self.heads, t, t)

                aggregated = torch.einsum("bhts,bhsd->bhtd", attn, v)
            # TanhNorm: direction-preserving norm cap on the unnormalized sum.
            norms = torch.linalg.vector_norm(aggregated, dim=-1, keepdim=True)
            aggregated = aggregated * (torch.tanh(norms) / norms.clamp_min(1e-6))

            out = aggregated * F.silu(g).tanh()
            out = out * self.log_head_wise_scale.exp().view(1, self.heads, 1, 1)

        out = out.transpose(1, 2).reshape(b, t, self.dim_values * self.heads)
        return self.to_out(out)

    def _forward_cached(self, x: torch.Tensor, cache, cache_lengths) -> torch.Tensor:
        """Score ``t`` new tokens against the stored keys, appending them first.

        ``cache_lengths`` holds each row's absolute position and the caller owns
        advancing it: ``MiniPLE._decoder`` adds ``t`` after the block loop, so a
        direct module call must do the same or the next call overwrites slots.
        Every index, mask and gather is a tensor expression of constant shape,
        so the single-token decode stays CUDA-graph capturable.
        """
        if cache_lengths is None:
            raise ValueError(
                "screening cached decoding needs cache_lengths: MiPE rotates by "
                "absolute position, so the cache cannot infer its own offset"
            )
        keys_cache, values_cache = cache
        b, t, _ = x.shape
        if t > self.cfg.max_seq_len:
            raise ValueError(f"sequence length {t} exceeds max_seq_len={self.cfg.max_seq_len}")
        # A host-side read of cache_lengths would stall the decode step and break
        # CUDA-graph capture, so the context bound is checked from shapes here;
        # inference.KVGenerator enforces the real prompt+continuation limit.
        if keys_cache.shape[2] < self.cfg.max_seq_len:
            raise ValueError(
                f"cache holds {keys_cache.shape[2]} positions, expected "
                f"max_seq_len={self.cfg.max_seq_len}"
            )

        h = self.norm(x)
        qg = self.to_queries_gates(h).view(
            b, t, self.heads, self.dim_keys + self.dim_values).transpose(1, 2)
        kv = self.to_keys_values(h).view(
            b, t, self.heads, self.dim_keys + self.dim_values).transpose(1, 2)
        queries, gates = qg[..., :self.dim_keys], qg[..., self.dim_keys:]
        keys, values = kv[..., :self.dim_keys], kv[..., self.dim_keys:]

        device_type = x.device.type
        with torch.autocast(device_type=device_type, enabled=False):
            q, k, v, g = (t_.float() for t_ in (queries, keys, values, gates))
            q, k, v = (_l2norm(t_) for t_ in (q, k, v))
            start = cache_lengths.to(torch.long).view(b, 1)          # [B, 1]
            positions = start + torch.arange(t, device=x.device)     # [B, T]
            q, k = self._mipe(q, k, positions)

            # Append at the absolute positions with scatter (constant shapes).
            step = torch.arange(t, device=x.device).view(1, 1, t, 1)
            index = (start.view(b, 1, 1, 1) + step)
            keys_cache.scatter_(2, index.expand(b, self.heads, t, self.dim_keys), k)
            values_cache.scatter_(2, index.expand(b, self.heads, t, self.dim_values), v)

            r = self.log_inverse_acceptance_width.exp() + 1.0  # [H]
            w = self.log_window.exp()  # [H]
            slot = torch.arange(keys_cache.shape[2], device=x.device).view(1, 1, 1, -1)
            valid = (slot < (start + t).view(b, 1, 1, 1)).to(torch.float32)  # [B,1,1,S]
            out = torch.empty(b, self.heads, t, self.dim_values,
                              device=x.device, dtype=torch.float32)
            for m0 in range(0, t, _CACHE_QUERY_BLOCK):
                m1 = min(m0 + _CACHE_QUERY_BLOCK, t)
                # Unwritten slots hold zeros, but mask before squaring so the
                # comparison never depends on uninitialized or stale memory.
                sim = torch.einsum("bhtd,bhsd->bhts", q[:, :, m0:m1], keys_cache)
                sim = torch.where(valid > 0, sim, torch.zeros((), device=x.device,
                                                              dtype=torch.float32))
                screened = 1.0 - r.view(1, self.heads, 1, 1) * (1.0 - sim)
                attn = screened.relu_().square()

                distance = slot - positions[:, None, m0:m1, None]  # [B,1,t,S]
                w4 = w.view(1, self.heads, 1, 1)
                within = (distance <= 0) & (distance > -w4)
                soft = torch.where(
                    within, 0.5 * (torch.cos(math.pi * distance / w4) + 1.0),
                    torch.zeros((), device=x.device, dtype=torch.float32),
                )
                attn = attn * soft * valid
                out[:, :, m0:m1] = torch.einsum("bhts,bhsd->bhtd", attn, values_cache)

            norms = torch.linalg.vector_norm(out, dim=-1, keepdim=True)
            out = out * (torch.tanh(norms) / norms.clamp_min(1e-6))
            out = out * F.silu(g).tanh()
            out = out * self.log_head_wise_scale.exp().view(1, self.heads, 1, 1)

        out = out.transpose(1, 2).reshape(b, t, self.dim_values * self.heads)
        return self.to_out(out)
