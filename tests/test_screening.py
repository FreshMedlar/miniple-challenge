"""CPU correctness checks for the Multiscreen screening attention candidate.

Covers the declared checks for the Track-A screening arm: causality (query at t
attends only to keys s <= t), the learned window's reach, per-row independence,
zero-init functional equality with the baseline, gradient routing, parameter
accounting (including the optimizer's group coverage), and config round-trip.
"""
from dataclasses import asdict
import json
from pathlib import Path
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from model import MiniPLE, MiniPLEConfig
from muon import MuonAdamW
from screening import ScreeningAttention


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


class ScreeningAttentionTests(unittest.TestCase):
    def _module(self, is_local=True):
        return ScreeningAttention(tiny_config(screening_enabled=True), is_local=is_local)

    def test_causal_query_attends_only_to_past(self):
        torch.manual_seed(0)
        attn = self._module().eval()
        x = torch.randn(1, 16, 16)
        base = attn(x)
        changed = x.clone()
        changed[0, 10] += 3.0
        moved = attn(changed)
        # A key change at position 10 must not affect queries before it.
        self.assertTrue(torch.equal(base[:, :10], moved[:, :10]))
        self.assertFalse(torch.equal(base[:, 10:], moved[:, 10:]))

    def test_learned_window_bounds_reach(self):
        torch.manual_seed(0)
        attn = self._module(is_local=True).eval()  # window init = local_window = 8
        x = torch.randn(1, 32, 16)
        base = attn(x)
        changed = x.clone()
        changed[0, 5] += 5.0  # distance from query 30 is 25 > window 8
        moved = attn(changed)
        self.assertTrue(torch.equal(base[:, 30:], moved[:, 30:]))
        self.assertFalse(torch.equal(base[:, 6:8], moved[:, 6:8]))

    def test_rows_are_independent(self):
        torch.manual_seed(0)
        attn = self._module().eval()
        x = torch.randn(3, 16, 16)
        batched = attn(x)
        for row in range(3):
            alone = attn(x[row: row + 1])
            self.assertTrue(torch.equal(batched[row: row + 1], alone))

    def test_construction_and_forward_are_deterministic(self):
        torch.manual_seed(0)
        attn_a = self._module(is_local=False).eval()  # global window -> MiPE identity
        torch.manual_seed(0)
        attn_b = ScreeningAttention(
            tiny_config(screening_enabled=True), is_local=False).eval()
        x = torch.randn(2, 16, 16)
        self.assertTrue(torch.equal(attn_a(x), attn_b(x)))
        # Same weights, same input: repeated call is bit-identical.
        self.assertTrue(torch.equal(attn_a(x), attn_a(x)))

    def test_cached_path_requires_absolute_positions(self):
        """MiPE rotates by absolute position, so a cache without lengths is a bug."""
        attn = self._module()
        cache = attn.allocate_cache(1, torch.device("cpu"))
        with self.assertRaises(ValueError):
            attn(torch.randn(1, 4, 16), None, kv_cache=cache, cache_lengths=None)


class ModelIntegrationTests(unittest.TestCase):
    def test_zero_init_projection_matches_baseline_function(self):
        torch.manual_seed(1337)
        baseline = MiniPLE(tiny_config(screening_enabled=False))
        candidate = MiniPLE(tiny_config(screening_enabled=True))
        # Give the candidate the baseline's shared weights; the attention output
        # projections are zero in both, so the models start as the same function.
        candidate.load_state_dict(baseline.state_dict(), strict=False)
        ids = torch.randint(0, 32, (2, 16))
        with torch.no_grad():
            base_logits = baseline(ids, return_logits=True)["logits"]
            cand_logits = candidate(ids, return_logits=True)["logits"]
        self.assertTrue(torch.equal(base_logits, cand_logits))

    def test_parameter_accounting(self):
        disabled = MiniPLE(tiny_config(screening_enabled=False))
        enabled = MiniPLE(tiny_config(screening_enabled=True))
        cfg = tiny_config(screening_enabled=True)
        h, d, hd, kv = cfg.n_heads, cfg.d_model, cfg.head_dim, cfg.n_kv_heads
        dk, dv = cfg.screening_dim_keys, cfg.screening_dim_values
        gqa = (d * (h * hd + 2 * kv * hd) + (h * hd) * d + h + 2 * hd)  # per block
        scr = (2 * d * h * (dk + dv) + (h * dv) * d + 3 * h)            # per block
        expected_delta = cfg.n_layers * (scr - gqa)
        self.assertEqual(enabled.num_total_parameters(),
                         disabled.num_total_parameters() + expected_delta)
        # Every parameter is accounted for exactly once; nothing is frozen.
        self.assertEqual(enabled.num_total_parameters(), enabled.num_parameters())
        self.assertEqual(enabled.num_frozen_parameters(), 0)

    def test_gradients_reach_screening_parameters(self):
        torch.manual_seed(1337)
        model = MiniPLE(tiny_config(screening_enabled=True))
        ids = torch.randint(0, 32, (2, 16))
        targets = torch.randint(0, 32, (2, 16))
        loss = model(ids, targets)
        # Break the zero-init attention output so gradients reach the core.
        with torch.no_grad():
            for block in model.blocks:
                block.attn.to_out.weight.normal_(std=0.02)
        loss = model(ids, targets)
        loss.backward()
        for block in model.blocks:
            self.assertIsNotNone(block.attn.to_queries_gates.weight.grad)
            self.assertIsNotNone(block.attn.to_keys_values.weight.grad)
            self.assertIsNotNone(block.attn.to_out.weight.grad)
            self.assertIsNotNone(block.attn.log_inverse_acceptance_width.grad)
            self.assertIsNotNone(block.attn.log_window.grad)
            self.assertIsNotNone(block.attn.log_head_wise_scale.grad)

    def test_model_causality(self):
        torch.manual_seed(1337)
        model = MiniPLE(tiny_config(screening_enabled=True)).eval()
        with torch.no_grad():
            for block in model.blocks:
                block.attn.to_out.weight.normal_(std=0.02)
        ids = torch.randint(0, 32, (1, 24))
        changed = ids.clone()
        changed[0, 12] = (changed[0, 12] + 1) % 32
        with torch.no_grad():
            base = model(ids, return_logits=True)["logits"]
            moved = model(changed, return_logits=True)["logits"]
        self.assertTrue(torch.equal(base[:, :12], moved[:, :12]))
        self.assertFalse(torch.equal(base[:, 12:], moved[:, 12:]))

    def test_optimizer_groups_cover_every_parameter(self):
        model = MiniPLE(tiny_config(screening_enabled=True))
        optimizer = MuonAdamW(model, lr=1e-3, muon_lr=1e-3, weight_decay=0.1,
                             betas=(0.9, 0.95))
        covered = [id(p) for group in optimizer.param_groups for p in group["params"]]
        expected = {id(p) for p in model.parameters() if p.requires_grad}
        self.assertEqual(set(covered), expected)
        self.assertEqual(len(covered), len(set(covered)))

    def test_config_round_trips_through_json(self):
        cfg = tiny_config(screening_enabled=True)
        restored = MiniPLEConfig.from_checkpoint(
            json.loads(json.dumps(asdict(cfg), default=list))
        )
        self.assertEqual(restored.screening_enabled, True)
        self.assertEqual(restored.screening_dim_keys, cfg.screening_dim_keys)
        self.assertEqual(restored.screening_dim_values, cfg.screening_dim_values)
        # A pre-screening checkpoint has no screening keys and must restore with
        # screening disabled (baseline resume compatibility).
        old = {k: v for k, v in json.loads(
            json.dumps(asdict(tiny_config(screening_enabled=False)), default=list)
        ).items() if not k.startswith("screening_")}
        self.assertFalse(any(k.startswith("screening_") for k in old))
        restored_old = MiniPLEConfig.from_checkpoint(old)
        self.assertEqual(restored_old.screening_enabled, False)
        # Pre-cleanup checkpoints carry archived-candidate config keys (the
        # frozen reservoir bank); unknown keys must not block restoration.
        legacy = dict(old)
        legacy["reservoir_enabled"] = False
        self.assertFalse(MiniPLEConfig.from_checkpoint(legacy).screening_enabled)


if __name__ == "__main__":
    unittest.main()
