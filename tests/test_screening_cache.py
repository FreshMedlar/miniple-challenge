"""CPU equivalence checks for screening's KV-cache decoding path.

The claim the cache makes is narrow and testable: scoring tokens against stored
keys is the *same function* as the fresh-window forward, not an approximation.
Three properties pin it down — chunked prefill equals one-shot forward, single
token decode equals re-running the prefix, and the learned window's hard
truncation changes nothing because its outside-window weight is exactly zero.
Plus the storage rules: FP32 keys even for a BF16 model, and per-module cache
layouts through ``MiniPLE.new_kv_cache``.

Nothing here needs CUDA; the FlashAttention/cuda-graph half of inference.py is
GPU-only and is not exercised.
"""
from pathlib import Path
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from model import MiniPLE, MiniPLEConfig


def tiny_config(**overrides):
    base = dict(
        vocab_size=32, max_seq_len=32, n_layers=2, d_model=16, d_ff=32,
        n_heads=2, n_kv_heads=1, head_dim=8, local_window=8,
        attention_pattern="GL", ple_dim=4, attn_backend="sdpa",
        loss_backend="chunked", screening_enabled=True,
        screening_dim_keys=4, screening_dim_values=8,
    )
    base.update(overrides)
    return MiniPLEConfig(**base)


def build(**overrides):
    torch.manual_seed(1337)
    model = MiniPLE(tiny_config(**overrides))
    # Zero-initialised output projections would hide attention errors behind a
    # zero multiplier; scale them up so the comparison is sensitive.
    with torch.no_grad():
        for block in model.blocks:
            block.attn.to_out.weight.normal_(std=0.2)
    return model.eval()


def fresh_hidden(model, tokens):
    """Fresh-window forward, the reference this candidate trains and validates with."""
    with torch.no_grad():
        return model._decoder(tokens)


def cached_hidden(model, tokens, chunk):
    """Feed ``tokens`` through the cache in fixed chunks, returning every hidden row."""
    cache = model.new_kv_cache(tokens.shape[0])
    lengths = torch.zeros(tokens.shape[0], dtype=torch.int32)
    hidden = []
    with torch.no_grad():
        for start in range(0, tokens.shape[1], chunk):
            piece = tokens[:, start:start + chunk]
            hidden.append(model._decoder(piece, cache, lengths))
    return torch.cat(hidden, dim=1), cache, lengths


class CachedDecodingTests(unittest.TestCase):
    def test_chunked_prefill_matches_the_fresh_window_forward(self):
        model = build()
        tokens = torch.randint(0, 32, (1, 20))
        reference = fresh_hidden(model, tokens)
        cached, _, lengths = cached_hidden(model, tokens, chunk=7)
        self.assertEqual(int(lengths), 20)
        torch.testing.assert_close(cached, reference, atol=1e-5, rtol=1e-4)

    def test_single_token_decode_matches_rerunning_the_prefix(self):
        model = build()
        tokens = torch.randint(0, 32, (1, 12))
        cache = model.new_kv_cache(1)
        lengths = torch.zeros(1, dtype=torch.int32)
        with torch.no_grad():
            model._decoder(tokens[:, :6], cache, lengths)
            for index in range(6, tokens.shape[1]):
                logits = model.forward_cached(tokens[:, index:index + 1], cache, lengths)
                reference = fresh_hidden(model, tokens[:, :index + 1])[:, -1]
                expected = torch.nn.functional.linear(
                    reference, model.token_embedding.weight)
                torch.testing.assert_close(logits, expected, atol=1e-5, rtol=1e-4)

    def test_window_truncation_is_exact(self):
        """Keys older than the learned window are multiplied by exactly zero."""
        model = build()
        with torch.no_grad():
            for block in model.blocks:
                # A window far shorter than the sequence: if the cache leaked
                # older keys, the fresh-window reference would not match.
                block.attn.log_window.fill_(torch.log(torch.tensor(4.0)))
        tokens = torch.randint(0, 32, (1, 24))
        reference = fresh_hidden(model, tokens)
        cached, _, _ = cached_hidden(model, tokens, chunk=5)
        torch.testing.assert_close(cached, reference, atol=1e-5, rtol=1e-4)

    def test_batches_with_uneven_chunking_match(self):
        model = build()
        tokens = torch.randint(0, 32, (2, 16))
        reference = fresh_hidden(model, tokens)
        cached, _, _ = cached_hidden(model, tokens, chunk=16)
        torch.testing.assert_close(cached, reference, atol=1e-5, rtol=1e-4)

    def test_repeat_decode_is_bit_identical(self):
        model = build()
        tokens = torch.randint(0, 32, (1, 8))
        first, _, _ = cached_hidden(model, tokens, chunk=8)
        second, _, _ = cached_hidden(model, tokens, chunk=8)
        self.assertTrue(torch.equal(first, second))

    def test_cache_is_fp32_even_for_a_bfloat16_model(self):
        model = build()
        cache = model.new_kv_cache(2)
        for keys, values in cache:
            self.assertEqual(keys.dtype, torch.float32)
            self.assertEqual(values.dtype, torch.float32)
            self.assertEqual(keys.shape, (2, 2, 32, 4))
            self.assertEqual(values.shape, (2, 2, 32, 8))

        # Mixed precision is the real inference condition: the scored core runs
        # FP32 (autocast disabled inside the block) while the surrounding
        # linears are BF16 under autocast, exactly as in training.
        model = model.to(torch.bfloat16).eval()
        tokens = torch.randint(0, 32, (1, 10))
        cache = model.new_kv_cache(1)
        lengths = torch.zeros(1, dtype=torch.int32)
        with torch.no_grad(), torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            reference = model._decoder(tokens)
            hidden = []
            for start in range(0, tokens.shape[1], 4):
                hidden.append(model._decoder(tokens[:, start:start + 4], cache, lengths))
            cached = torch.cat(hidden, dim=1)
        self.assertTrue(torch.isfinite(cached).all())
        torch.testing.assert_close(cached.float(), reference.float(), atol=2e-2, rtol=2e-2)

    def test_cache_layout_follows_the_attention_module(self):
        screening = build()
        baseline = MiniPLE(tiny_config(screening_enabled=False)).eval()
        baseline_cache = baseline.new_kv_cache(3)
        screening_cache = screening.new_kv_cache(3)
        self.assertEqual(len(baseline_cache), len(baseline.blocks))
        for keys, values in baseline_cache:
            # GQA shares KV heads: [B, seq, n_kv_heads, head_dim].
            self.assertEqual(keys.shape, (3, 32, 1, 8))
        for keys, values in screening_cache:
            # Screening keeps one key/value per attention head.
            self.assertEqual(keys.shape, (3, 2, 32, 4))
            self.assertEqual(values.shape, (3, 2, 32, 8))

    def test_mipe_matches_the_original_formula(self):
        """The positions refactor must not move training's rotation by an ulp."""
        attn = build().blocks[0].attn
        q = torch.randn(1, attn.heads, 6, attn.dim_keys)
        k = torch.randn(1, attn.heads, 6, attn.dim_keys)
        with torch.no_grad():
            got_q, got_k = attn._mipe(q, k, torch.arange(6))
            # Original implementation: outer product over arange(t).
            w = attn.log_window
            gamma = torch.where(w < attn.window_threshold,
                                0.5 * (torch.cos(torch.pi * w / attn.window_threshold) + 1.0),
                                torch.zeros_like(w))
            freq = torch.pi * gamma / w
            angles = torch.outer(torch.arange(6, dtype=torch.float32), freq)
            cos = torch.cos(angles).t()[None, :, :, None]
            sin = torch.sin(angles).t()[None, :, :, None]

            def rotate(x):
                x0, x1 = x[..., :1], x[..., 1:2]
                return torch.cat((torch.cat((x0 * cos - x1 * sin, x0 * sin + x1 * cos), -1),
                                  x[..., 2:]), dim=-1)
            expected_q, expected_k = rotate(q), rotate(k)
        torch.testing.assert_close(got_q, expected_q, atol=0.0, rtol=0.0)
        torch.testing.assert_close(got_k, expected_k, atol=0.0, rtol=0.0)

    def test_shrinking_cache_is_rejected(self):
        model = build()
        cache = model.new_kv_cache(1)
        short = (cache[0][0][:, :, :8], cache[0][1][:, :, :8])
        with self.assertRaises(ValueError):
            model.blocks[0].attn(torch.randn(1, 2, 16), None,
                                  kv_cache=short,
                                  cache_lengths=torch.zeros(1, dtype=torch.int32))


if __name__ == "__main__":
    unittest.main()
