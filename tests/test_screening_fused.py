"""CPU correctness checks for the fused screening core (screening_fused.py).

Validates the 3090-plan fused path (docs/OPTIMIZATION_3090.md) against the eager
screening implementation: the tile-decomposed reference forward against the
materialized einsum formulation, the hand-derived backward against autograd,
causality, learned-window band boundaries, determinism, config validation and
round-trip, and model integration including the zero-init functional-equality
property. The Triton kernels are GPU-only (plan phases P2/P3); they are not
exercised here.
"""
from dataclasses import asdict
import json
import math
from pathlib import Path
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from model import MiniPLE, MiniPLEConfig
from muon import MuonAdamW
from screening import ScreeningAttention
from screening_fused import (
    screening_core_backward_reference,
    screening_core_reference,
)


def tiny_config(**overrides):
    base = dict(
        vocab_size=32, max_seq_len=64, n_layers=2, d_model=16, d_ff=32,
        n_heads=2, n_kv_heads=1, head_dim=8, local_window=8,
        attention_pattern="GL", ple_dim=4, attn_backend="sdpa",
        loss_backend="chunked",
        screening_dim_keys=4, screening_dim_values=8,
    )
    base.update(overrides)
    return MiniPLEConfig(**base)


def _core_inputs(b=2, h=2, t=48, dk=4, dv=8, seed=0):
    gen = torch.Generator().manual_seed(seed)
    q = torch.nn.functional.normalize(torch.randn(b, h, t, dk, generator=gen), dim=-1)
    k = torch.nn.functional.normalize(torch.randn(b, h, t, dk, generator=gen), dim=-1)
    v = torch.nn.functional.normalize(torch.randn(b, h, t, dv, generator=gen), dim=-1)
    r = torch.tensor([2.0, 3.5])[:h].clone()
    w = torch.tensor([13.0, 48.0])[:h].clone()
    return q, k, v, r, w


def _eager_core(q, k, v, r, w):
    """The materialized formulation of screening.py's eager branch."""
    b, h, t, _ = q.shape
    sim = torch.einsum("bhtd,bhsd->bhts", q, k)
    screened = 1.0 - r.view(1, h, 1, 1) * (1.0 - sim)
    attn = screened.relu().square()
    pos = torch.arange(t)
    d = pos[None, :] - pos[:, None]
    w4 = w.view(1, h, 1, 1)
    within = (d <= 0) & (d > -w4)
    soft = torch.where(within, 0.5 * (torch.cos(math.pi * d / w4) + 1.0),
                       torch.zeros(()))
    attn = attn * soft.view(1, h, t, t)
    return torch.einsum("bhts,bhsd->bhtd", attn, v)


class CoreMathTests(unittest.TestCase):
    """The tile reference and hand backward are the executable kernel spec."""

    def test_reference_forward_matches_eager_core(self):
        q, k, v, r, w = _core_inputs()
        torch.testing.assert_close(
            screening_core_reference(q, k, v, r, w), _eager_core(q, k, v, r, w),
            rtol=1e-5, atol=1e-6)

    def test_reference_forward_matches_eager_core_band_edges(self):
        # w below one block, w not a block multiple, and w beyond T (global head).
        q, k, v, r, w = _core_inputs(t=48)
        for w_vals in ([3.0, 3.0], [37.0, 5.0], [90.0, 90.0]):
            w = torch.tensor(w_vals)
            torch.testing.assert_close(
                screening_core_reference(q, k, v, r, w), _eager_core(q, k, v, r, w),
                rtol=1e-5, atol=1e-6)

    def test_hand_backward_matches_autograd(self):
        q, k, v, r, w = _core_inputs()
        leafs = [t_.detach().clone().requires_grad_(True) for t_ in (q, k, v, r, w)]
        out = _eager_core(*leafs)
        d_a = torch.randn_like(out)
        grads = torch.autograd.grad(out, leafs, grad_outputs=d_a)
        dq, dk, dv, dr, dw = screening_core_backward_reference(
            q, k, v, d_a, r, w)
        for name, hand, auto in zip(("dq", "dk", "dv", "dr", "dw"),
                                    (dq, dk, dv, dr, dw), grads):
            torch.testing.assert_close(hand, auto, rtol=1e-4, atol=1e-6,
                                       msg=lambda m: f"{name}: {m}")

    def test_hand_backward_matches_autograd_band_edges(self):
        q, k, v, r, _ = _core_inputs(t=48)
        for w_vals in ([3.0, 37.0], [90.0, 3.0]):
            w = torch.tensor(w_vals)
            leafs = [t_.detach().clone().requires_grad_(True) for t_ in (q, k, v, r, w)]
            out = _eager_core(*leafs)
            d_a = torch.randn_like(out)
            grads = torch.autograd.grad(out, leafs, grad_outputs=d_a)
            hand = screening_core_backward_reference(q, k, v, d_a, r, w)
            for name, h_, a_ in zip(("dq", "dk", "dv", "dr", "dw"), hand, grads):
                torch.testing.assert_close(h_, a_, rtol=1e-4, atol=1e-6,
                                           msg=lambda m, n=name: f"{n}: {m}")

    def test_reference_is_deterministic(self):
        q, k, v, r, w = _core_inputs()
        d_a = torch.randn_like(v)
        self.assertTrue(torch.equal(screening_core_reference(q, k, v, r, w),
                                    screening_core_reference(q, k, v, r, w)))
        first = screening_core_backward_reference(q, k, v, d_a, r, w)
        second = screening_core_backward_reference(q, k, v, d_a, r, w)
        for a_, b_ in zip(first, second):
            self.assertTrue(torch.equal(a_, b_))

    def test_threshold_zero_rows_propagate_zero_gradient(self):
        # With r huge, relu(1 - r(1 - sim)) is 0 almost everywhere: gradients
        # must vanish exactly like autograd's.
        q, k, v, r, w = _core_inputs()
        r = torch.tensor([1e6, 1e6])
        d_a = torch.randn_like(v)
        dq, dk, dv, dr, dw = screening_core_backward_reference(q, k, v, d_a, r, w)
        for g in (dq, dk, dv, dr, dw):
            self.assertTrue(torch.count_nonzero(g) == 0)
        self.assertTrue(torch.count_nonzero(screening_core_reference(q, k, v, r, w)) == 0)


def _paired_modules(seed=0, is_local=True, **overrides):
    """Eager and fused attention modules with identical weights."""
    cfg_args = dict(screening_enabled=True, **overrides)
    torch.manual_seed(seed)
    eager = ScreeningAttention(tiny_config(**cfg_args), is_local=is_local).eval()
    torch.manual_seed(seed)
    fused = ScreeningAttention(
        tiny_config(screening_fused=True, **cfg_args), is_local=is_local).eval()
    return eager, fused


class FusedModuleTests(unittest.TestCase):
    def test_fused_forward_matches_eager(self):
        eager, fused = _paired_modules()
        x = torch.randn(2, 32, 16)
        torch.testing.assert_close(fused(x), eager(x), rtol=1e-5, atol=1e-6)

    def test_fused_backward_matches_eager(self):
        eager, fused = _paired_modules()
        eager.train()
        fused.train()
        x = torch.randn(2, 32, 16)
        weight = torch.randn(2, 32, 16)
        outs, grads = [], []
        for attn in (eager, fused):
            attn.zero_grad()
            loss = (attn(x) * weight).sum()
            loss.backward()
            outs.append(loss.detach())
            grads.append({n: p.grad.clone() for n, p in attn.named_parameters()})
        torch.testing.assert_close(outs[0], outs[1], rtol=1e-5, atol=1e-6)
        for name in grads[0]:
            torch.testing.assert_close(grads[0][name], grads[1][name],
                                       rtol=1e-4, atol=1e-6,
                                       msg=lambda m, n=name: f"{n}: {m}")

    def test_fused_causal_query_attends_only_to_past(self):
        _, fused = _paired_modules()
        x = torch.randn(1, 16, 16)
        base = fused(x)
        changed = x.clone()
        changed[0, 10] += 3.0
        moved = fused(changed)
        self.assertTrue(torch.equal(base[:, :10], moved[:, :10]))
        self.assertFalse(torch.equal(base[:, 10:], moved[:, 10:]))

    def test_fused_learned_window_bounds_reach(self):
        eager, fused = _paired_modules(is_local=True)  # window init = local_window = 8
        x = torch.randn(1, 32, 16)
        changed = x.clone()
        changed[0, 5] += 5.0  # distance from query 30 is 25 > window 8
        for attn in (eager, fused):
            base = attn(x)
            moved = attn(changed)
            self.assertTrue(torch.equal(base[:, 30:], moved[:, 30:]))
            self.assertFalse(torch.equal(base[:, 6:8], moved[:, 6:8]))

    def test_fused_window_off_grid_value_still_matches(self):
        # w = 13 (not a block multiple) must behave identically in both paths.
        eager, fused = _paired_modules(is_local=True)
        for attn in (eager, fused):
            with torch.no_grad():
                attn.log_window.fill_(math.log(13.0))
        x = torch.randn(2, 48, 16)
        torch.testing.assert_close(fused(x), eager(x), rtol=1e-5, atol=1e-6)

    def test_fused_rows_are_independent_and_deterministic(self):
        _, fused = _paired_modules()
        x = torch.randn(3, 16, 16)
        batched = fused(x)
        for row in range(3):
            self.assertTrue(torch.equal(batched[row: row + 1], fused(x[row: row + 1])))
        self.assertTrue(torch.equal(fused(x), fused(x)))

    def test_cached_decode_agrees_with_the_fused_forward(self):
        """The fused core is the training forward; decoding must not change it.

        A module trained with the fused core decodes through the eager cached
        path (MiniPLE._decoder drives it and advances the position), so the two
        have to agree — otherwise the fused arm's inference numbers would
        describe a different function than its training.
        """
        torch.manual_seed(1337)
        model = MiniPLE(tiny_config(screening_enabled=True,
                                    screening_fused=True)).eval()
        with torch.no_grad():
            for block in model.blocks:
                # Window far shorter than the sequence, and a non-zero output
                # projection so the comparison is sensitive.
                block.attn.log_window.fill_(math.log(13.0))
                block.attn.to_out.weight.normal_(std=0.2)
        tokens = torch.randint(0, 32, (1, 24))
        with torch.no_grad():
            reference = model._decoder(tokens)
            cache = model.new_kv_cache(1)
            lengths = torch.zeros(1, dtype=torch.int32)
            rows = [model._decoder(tokens[:, start:start + 6], cache, lengths)
                    for start in range(0, 24, 6)]
        torch.testing.assert_close(torch.cat(rows, dim=1), reference,
                                   rtol=1e-5, atol=1e-6)

    def test_cached_path_requires_cache_lengths(self):
        _, fused = _paired_modules()
        cache = fused.allocate_cache(1, torch.device("cpu"))
        with self.assertRaises(ValueError):
            fused(torch.randn(1, 4, 16), None, kv_cache=cache, cache_lengths=None)


class ConfigAndIntegrationTests(unittest.TestCase):
    def test_config_validation(self):
        with self.assertRaises(ValueError):
            tiny_config(screening_fused=True).validate()
        tiny_config(screening_enabled=True, screening_fused=True).validate()
        with self.assertRaises(ValueError):
            tiny_config(screening_enabled=True,
                        screening_fused="yes").validate()

    def test_config_round_trips_through_json(self):
        cfg = tiny_config(screening_enabled=True, screening_fused=True)
        restored = MiniPLEConfig.from_checkpoint(
            json.loads(json.dumps(asdict(cfg), default=list)))
        self.assertEqual(restored.screening_fused, True)
        # A pre-fused checkpoint has no fused key and must restore to eager.
        old = {k: v for k, v in json.loads(
            json.dumps(asdict(tiny_config(screening_enabled=True)), default=list)
        ).items() if not k.startswith("screening_fused")}
        self.assertFalse(any(k == "screening_fused" for k in old))
        self.assertEqual(MiniPLEConfig.from_checkpoint(old).screening_fused, False)

    def test_fused_model_matches_eager_model_at_zero_init(self):
        torch.manual_seed(1337)
        eager = MiniPLE(tiny_config(screening_enabled=True))
        torch.manual_seed(1337)
        fused = MiniPLE(tiny_config(screening_enabled=True, screening_fused=True))
        self.assertEqual(fused.num_total_parameters(), eager.num_total_parameters())
        ids = torch.randint(0, 32, (2, 16))
        with torch.no_grad():
            base_logits = eager(ids, return_logits=True)["logits"]
            fused_logits = fused(ids, return_logits=True)["logits"]
        torch.testing.assert_close(fused_logits, base_logits, rtol=1e-5, atol=1e-6)

    def test_fused_model_backward_touches_every_parameter(self):
        torch.manual_seed(1337)
        fused = MiniPLE(tiny_config(screening_enabled=True, screening_fused=True))
        ids = torch.randint(0, 32, (2, 16))
        fused(ids, ids).backward()
        for name, p in fused.named_parameters():
            if p.requires_grad:
                self.assertIsNotNone(p.grad, f"no gradient for {name}")

    def test_optimizer_groups_cover_every_parameter(self):
        model = MiniPLE(tiny_config(screening_enabled=True, screening_fused=True))
        optimizer = MuonAdamW(model, lr=1e-3, muon_lr=1e-3, weight_decay=0.1,
                             betas=(0.9, 0.95))
        covered = [id(p) for group in optimizer.param_groups for p in group["params"]]
        expected = {id(p) for p in model.parameters() if p.requires_grad}
        self.assertEqual(set(covered), expected)
        self.assertEqual(len(covered), len(set(covered)))


if __name__ == "__main__":
    unittest.main()
