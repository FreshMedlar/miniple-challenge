"""Frozen multi-timescale reservoir bank over the token-id stream.

Track-A candidate component (see proposals/2026-11-27-frozen-reservoir-ple-projection.md).
Four frozen leaky-integrator reservoirs with timescales tau ~ 1/(alpha*(1-rho))
scan the raw token-id stream causally and produce, per position, a deterministic
FP32 summary of recent token history. Nothing inside the recurrence is trained:
gradients flow only through the trainable projection in model.MiniPLE.

Design constraints encoded here:
- The bank is a deterministic function of ``input_ids`` only. It never touches the
  trainable token embedding, so states can be reasoned about independently of
  training and resume identically.
- All construction randomness comes from a dedicated generator seeded by
  ``cfg.reservoir_seed`` (default 1337). The bank therefore does not consume the
  global RNG stream, and a fresh construction is bit-identical for a fixed config.
- The recurrence runs in FP32 with autocast disabled; 2048 steps of BF16
  recurrence would drift. Weights are re-cast to FP32 on every call so an
  inference-time ``model.to(dtype=bf16)`` cannot degrade the scan.
- Each 2048-token training/validation window starts from h0 = 0. The optional
  carried state exists only for the chunked KV-cache generation path.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


class FrozenReservoirBank(nn.Module):
    """R parallel leaky tanh reservoirs over a fixed +/-1 token expansion.

    Per reservoir r and timestep t (independently per batch row):

        h_t = (1 - alpha_r) * h_{t-1} + alpha_r * tanh(W_in_r . e_t + W_rec_r . h_{t-1})

    with h_0 = 0 at the start of every window. The input expansion ``e_t`` is a
    sparse +/-1 code generated from the same dedicated generator, stored as an
    int8 buffer (never cast by ``.to(dtype)`` and never a parameter).
    """

    def __init__(self, cfg):
        super().__init__()
        self.vocab_size = cfg.vocab_size
        self.input_dim = cfg.reservoir_input_dim
        self.width = cfg.reservoir_width
        self.leaks = tuple(float(x) for x in cfg.reservoir_leaks)
        self.radii = tuple(float(x) for x in cfg.reservoir_radii)
        if len(self.leaks) != len(self.radii) or not self.leaks:
            raise ValueError("reservoir_leaks and reservoir_radii must be non-empty and equal length")
        self.n_reservoirs = len(self.leaks)

        generator = torch.Generator()
        generator.manual_seed(int(cfg.reservoir_seed))

        # Sparse +/-1 expansion: 32,768 Gaussian rows in 16 dimensions would be
        # heavily near-collinear; one random +/-1 code per token is fixed-width,
        # exact in any compute dtype, and free of stored parameters.
        expansion = torch.randint(
            0, 2, (self.vocab_size, self.input_dim), generator=generator, dtype=torch.int64
        )
        self.register_buffer(
            "expansion", (expansion * 2 - 1).to(torch.int8), persistent=False
        )

        # Input weights: rows scaled so std(W_in . e) = input_gain for the +/-1
        # code (e has norm sqrt(input_dim)), matching the recurrent drive at the
        # tanh operating point instead of inheriting unrelated nn defaults.
        scale = float(cfg.reservoir_input_gain) / math.sqrt(self.input_dim)
        w_in = torch.randn(
            (self.n_reservoirs, self.input_dim, self.width), generator=generator
        ) * scale

        # Recurrent weights. Default: Gaussian rescaled per reservoir so the
        # spectral radius (largest |eigenvalue|) equals the configured rho.
        # Orthogonal variant: a Haar-orthogonal matrix scaled by rho — exactly
        # norm-preserving rotations (no directional contraction bias), with the
        # spectral radius equal to rho by construction.
        self.orthogonal = bool(cfg.reservoir_orthogonal)
        rec_blocks = []
        for rho in self.radii:
            if self.orthogonal:
                matrix = torch.randn(
                    (self.width, self.width), generator=generator, dtype=torch.float64
                )
                q, r = torch.linalg.qr(matrix)
                signs = torch.diag(r).sign()
                signs[signs == 0] = 1.0
                rec_blocks.append((q * signs.unsqueeze(0)).float() * rho)
            else:
                w = torch.randn((self.width, self.width), generator=generator)
                radius = torch.linalg.eigvals(w).abs().max().item()
                if radius == 0.0:
                    raise RuntimeError("degenerate random recurrent matrix")
                rec_blocks.append(w * (rho / radius))
        w_rec = torch.stack(rec_blocks, dim=0)

        # Leak rates. Default: one scalar alpha per bank. Log-spaced variant: a
        # per-neuron ladder across the whole ensemble from min to max of the
        # configured leaks, split contiguously per bank — together with the
        # per-bank radii this tiles the full timescale range smoothly
        # (tau = 1/(alpha*(1-rho))), instead of four discrete timescales.
        if cfg.reservoir_log_leaks:
            low, high = min(self.leaks), max(self.leaks)
            ladder = torch.logspace(
                math.log10(high), math.log10(low), self.n_reservoirs * self.width
            )
            leak = ladder.view(self.n_reservoirs, self.width)
        else:
            leak = torch.tensor(self.leaks, dtype=torch.float32
                                ).repeat_interleave(self.width).view(
                self.n_reservoirs, self.width)

        # Frozen weights are nn.Parameters (not buffers) so they count in
        # model.parameters(), serialize into checkpoints, and are skipped by
        # optimizers via requires_grad=False.
        self.w_in = nn.Parameter(w_in.to(torch.float32), requires_grad=False)
        self.w_rec = nn.Parameter(w_rec.to(torch.float32), requires_grad=False)

        self.register_buffer("leak", leak.view(1, self.n_reservoirs, self.width).to(torch.float32),
                             persistent=False)

        # Transient carried state for the chunked KV-cache generation path.
        # A plain attribute (not a buffer): never serialized, never cast by
        # .to(dtype), and reallocated only through reset_carry().
        self._carry: torch.Tensor | None = None

    @property
    def output_dim(self) -> int:
        return self.n_reservoirs * self.width

    def reset_carry(self, batch_size: int, device: torch.device) -> None:
        """Start every generated sequence from h0 = 0 (called by inference callers).

        The carried tensor is zeroed in place, not reallocated: a captured
        CUDA decode graph holds a reference to it, and replacing the attribute
        would leave graph replays mutating the old storage.
        """
        if (self._carry is None or self._carry.shape[0] != batch_size
                or self._carry.device != device):
            self._carry = torch.zeros(
                (batch_size, self.n_reservoirs, self.width),
                device=device,
                dtype=torch.float32,
            )
        else:
            self._carry.zero_()

    def carry_for(self, batch_size: int, device: torch.device) -> torch.Tensor:
        if self._carry is None or self._carry.shape[0] != batch_size:
            self.reset_carry(batch_size, device)
        return self._carry

    def scan(self, input_ids: torch.Tensor, carry: torch.Tensor | None = None) -> torch.Tensor:
        """Return reservoir states for every position, shape [B, T, R*N] in FP32.

        With ``carry=None`` the scan starts from h0 = 0 (training and validation
        windows). Passing a carry tensor continues a generated sequence and
        updates it in place (the last argument tensor is copied into), which
        keeps the state mutable across CUDA-graph replays in cached decoding.
        """
        b, t = input_ids.shape
        r, d, n = self.n_reservoirs, self.input_dim, self.width
        device_type = input_ids.device.type
        with torch.autocast(device_type=device_type, enabled=False):
            code = self.expansion.index_select(0, input_ids.reshape(-1))
            u = code.view(b, t, d).to(torch.float32)
            w_in = self.w_in.to(torch.float32)
            w_rec = self.w_rec.to(torch.float32)
            leak = self.leak.to(torch.float32)
            retain = 1.0 - leak

            # Precompute every timestep's input drive once: one big matmul
            # instead of T small ones.
            drive = torch.einsum("btd,rdn->btrn", u, w_in)

            if carry is None:
                state = torch.zeros(
                    (b, r, n), device=input_ids.device, dtype=torch.float32
                )
            else:
                if carry.shape != (b, r, n) or carry.dtype != torch.float32:
                    raise ValueError("carry must be a [B, R, N] FP32 tensor")
                state = carry

            states = []
            for step in range(t):
                recurrent = torch.einsum("brn,rmn->brm", state, w_rec)
                state = retain * state + leak * torch.tanh(drive[:, step] + recurrent)
                states.append(state)

            if carry is not None:
                carry.copy_(state)

            del drive
            return torch.stack(states, dim=1).reshape(b, t, r * n)

    def forward(self, input_ids: torch.Tensor, carry: torch.Tensor | None = None) -> torch.Tensor:
        return self.scan(input_ids, carry)
