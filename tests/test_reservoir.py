"""CPU correctness checks for the frozen reservoir bank and its PLE injection.

Covers the Track-A candidate's declared checks: causality (state at t uses ids
<= t), per-row window independence and chunked-carry equivalence, deterministic
construction, gradient routing (projection trains, bank never does), parameter
accounting (frozen components count), zero-init functional equivalence with the
baseline, and config serialization round-trip.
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
from reservoir import FrozenReservoirBank


def tiny_config(**overrides):
    base = dict(
        vocab_size=32, max_seq_len=64, n_layers=2, d_model=16, d_ff=32,
        n_heads=2, n_kv_heads=1, head_dim=8, local_window=8,
        attention_pattern="GL", ple_dim=4, attn_backend="sdpa",
        loss_backend="chunked", reservoir_input_dim=6, reservoir_width=10,
        reservoir_leaks=(1.0, 0.5), reservoir_radii=(0.9, 0.95),
        reservoir_input_gain=0.5, reservoir_seed=1337,
    )
    base.update(overrides)
    return MiniPLEConfig(**base)


class ReservoirBankTests(unittest.TestCase):
    def test_causality_state_at_t_uses_only_ids_up_to_t(self):
        torch.manual_seed(0)
        bank = FrozenReservoirBank(tiny_config())
        ids = torch.randint(0, 32, (1, 32))
        changed = ids.clone()
        changed[0, 15] = (changed[0, 15] + 1) % 32
        base = bank(ids)
        moved = bank(changed)
        self.assertTrue(torch.equal(base[:, :15], moved[:, :15]))
        self.assertFalse(torch.equal(base[:, 15:], moved[:, 15:]))

    def test_rows_scan_independently(self):
        torch.manual_seed(0)
        bank = FrozenReservoirBank(tiny_config())
        ids = torch.randint(0, 32, (3, 32))
        batched = bank(ids)
        for row in range(3):
            alone = bank(ids[row: row + 1])
            self.assertTrue(torch.equal(batched[row: row + 1], alone))

    def test_chunked_carry_equals_full_window_scan(self):
        torch.manual_seed(0)
        bank = FrozenReservoirBank(tiny_config())
        ids = torch.randint(0, 32, (2, 32))
        full = bank(ids)
        bank.reset_carry(2, torch.device("cpu"))
        first = bank(ids[:, :16], bank.carry_for(2, torch.device("cpu")))
        second = bank(ids[:, 16:], bank.carry_for(2, torch.device("cpu")))
        self.assertTrue(torch.equal(torch.cat([first, second], dim=1), full))

    def test_construction_is_deterministic_and_seed_sensitive(self):
        cfg = tiny_config()
        bank_a = FrozenReservoirBank(cfg)
        bank_b = FrozenReservoirBank(cfg)
        self.assertTrue(torch.equal(bank_a.w_in, bank_b.w_in))
        self.assertTrue(torch.equal(bank_a.w_rec, bank_b.w_rec))
        self.assertTrue(torch.equal(bank_a.expansion, bank_b.expansion))
        other = FrozenReservoirBank(tiny_config(reservoir_seed=1338))
        self.assertFalse(torch.equal(bank_a.w_in, other.w_in))

    def test_spectral_radii_match_configuration(self):
        cfg = tiny_config()
        bank = FrozenReservoirBank(cfg)
        for block, radius in zip(bank.w_rec, cfg.reservoir_radii):
            actual = torch.linalg.eigvals(block).abs().max().item()
            self.assertAlmostEqual(actual, radius, places=4)

    def test_bank_is_scaled_haar_rotation(self):
        # The only construction: Haar-orthogonal recurrent blocks scaled by rho.
        cfg = tiny_config()
        bank = FrozenReservoirBank(cfg)
        for block, radius in zip(bank.w_rec, cfg.reservoir_radii):
            q = block / radius
            identity = torch.eye(cfg.reservoir_width)
            self.assertTrue(torch.allclose(q @ q.T, identity, atol=1e-4))
            self.assertAlmostEqual(
                torch.linalg.eigvals(block).abs().max().item(), radius, places=4)
        # The bank must remain causal and deterministic.
        ids = torch.randint(0, 32, (1, 16))
        self.assertEqual(bank(ids).shape, (1, 16, bank.output_dim))
        self.assertTrue(torch.equal(bank(ids), FrozenReservoirBank(cfg)(ids)))

    def test_log_leaks_ladder_spans_configured_range(self):
        cfg = tiny_config()
        bank = FrozenReservoirBank(cfg)
        leak = bank.leak.view(-1)
        self.assertAlmostEqual(float(leak.max()), max(cfg.reservoir_leaks), places=6)
        self.assertAlmostEqual(float(leak.min()), min(cfg.reservoir_leaks), places=6)
        # Strictly decreasing ladder across the flattened ensemble.
        self.assertTrue(bool((leak[1:] < leak[:-1]).all()))
        ids = torch.randint(0, 32, (1, 16))
        self.assertEqual(bank(ids).shape, (1, 16, bank.output_dim))


class ModelIntegrationTests(unittest.TestCase):
    def test_parameter_accounting_counts_frozen_bank(self):
        disabled = MiniPLE(tiny_config(reservoir_enabled=False))
        enabled = MiniPLE(tiny_config(reservoir_enabled=True))
        r, d, n = 2, 6, 10
        bank = r * (d * n + n * n)                     # 2 * (60 + 100) = 320
        projection = (r * n) * (2 * 4)                 # 20 * 8 = 160
        norm = r * n                                   # 20
        self.assertEqual(enabled.num_total_parameters(),
                         disabled.num_total_parameters() + bank + projection + norm)
        self.assertEqual(enabled.num_frozen_parameters(), bank)
        self.assertEqual(enabled.num_parameters(),
                         disabled.num_parameters() + projection + norm)
        # Every model parameter is accounted for exactly once.
        self.assertEqual(
            enabled.num_total_parameters(),
            enabled.num_parameters() + enabled.num_frozen_parameters(),
        )

    def test_gradients_reach_projection_not_bank(self):
        torch.manual_seed(1337)
        model = MiniPLE(tiny_config(reservoir_enabled=True))
        ids = torch.randint(0, 32, (2, 16))
        targets = torch.randint(0, 32, (2, 16))
        model(ids, targets).backward()
        self.assertIsNotNone(model.reservoir_proj.weight.grad)
        self.assertNotEqual(float(model.reservoir_proj.weight.grad.abs().sum()), 0.0)
        # The norm sits between the zero-initialized projection and the frozen
        # states, so its gradient exists but is exactly zero at initialization.
        self.assertIsNotNone(model.reservoir_norm.weight.grad)
        self.assertIsNone(model.reservoir_bank.w_in.grad)
        self.assertIsNone(model.reservoir_bank.w_rec.grad)
        self.assertFalse(model.reservoir_bank.w_in.requires_grad)

    def test_zero_init_projection_matches_baseline_function(self):
        torch.manual_seed(1337)
        baseline = MiniPLE(tiny_config(reservoir_enabled=False))
        candidate = MiniPLE(tiny_config(reservoir_enabled=True))
        # Give the candidate the baseline's shared weights; reservoir components
        # keep their (zero projection, unit norm) initialization.
        candidate.load_state_dict(baseline.state_dict(), strict=False)
        ids = torch.randint(0, 32, (2, 16))
        with torch.no_grad():
            base_logits = baseline(ids, return_logits=True)["logits"]
            cand_logits = candidate(ids, return_logits=True)["logits"]
        self.assertTrue(torch.allclose(base_logits, cand_logits, atol=0.0, rtol=0.0))
        self.assertTrue(torch.equal(base_logits, cand_logits))

    def test_carry_path_changes_outputs_consistently(self):
        # The cached path must continue state across chunks, not reset per call.
        torch.manual_seed(1337)
        model = MiniPLE(tiny_config(reservoir_enabled=True))
        candidate = MiniPLE(tiny_config(reservoir_enabled=True))
        candidate.load_state_dict(model.state_dict())
        for model_ in (model, candidate):
            for module in model_.modules():
                module.eval()
        ids = torch.randint(0, 32, (1, 24))
        model.reset_reservoir_carry(1, torch.device("cpu"))
        full = model.reservoir_bank(ids, model.reservoir_bank.carry_for(1, torch.device("cpu")))
        candidate.reset_reservoir_carry(1, torch.device("cpu"))
        part_one = candidate.reservoir_bank(
            ids[:, :8], candidate.reservoir_bank.carry_for(1, torch.device("cpu")))
        part_two = candidate.reservoir_bank(
            ids[:, 8:], candidate.reservoir_bank.carry_for(1, torch.device("cpu")))
        self.assertTrue(torch.equal(torch.cat([part_one, part_two], dim=1), full))

    def test_baseline_config_round_trips_through_json(self):
        cfg = tiny_config(reservoir_enabled=True)
        restored = MiniPLEConfig.from_checkpoint(
            json.loads(json.dumps(asdict(cfg), default=list))
        )
        self.assertEqual(restored.reservoir_enabled, True)
        self.assertEqual(tuple(restored.reservoir_leaks), cfg.reservoir_leaks)
        self.assertEqual(tuple(restored.reservoir_radii), cfg.reservoir_radii)
        self.assertEqual(restored.reservoir_seed, cfg.reservoir_seed)
        # A pre-change baseline checkpoint has no reservoir keys at all and
        # must restore with the reservoir disabled (baseline resume compat).
        old_checkpoint_config = {
            key: value for key, value in json.loads(
                json.dumps(asdict(tiny_config(reservoir_enabled=False)), default=list)
            ).items()
            if not key.startswith("reservoir_")
        }
        self.assertFalse(any(key.startswith("reservoir_") for key in old_checkpoint_config))
        restored_old = MiniPLEConfig.from_checkpoint(old_checkpoint_config)
        self.assertEqual(restored_old.reservoir_enabled, False)
        self.assertEqual(restored_old.reservoir_leaks, MiniPLEConfig().reservoir_leaks)


if __name__ == "__main__":
    unittest.main()
