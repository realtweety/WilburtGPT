import unittest

try:
    import torch
except ImportError:
    raise unittest.SkipTest("PyTorch is not installed")

from v6.model import ModelConfig, RotaryEmbedding, WilburtGPT


def tiny_config(**overrides):
    values = dict(vocab_size=128, context_length=16, n_layers=2, d_model=32,
                  n_heads=4, n_kv_heads=2, d_ff=64)
    values.update(overrides)
    return ModelConfig(**values)


class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_baseline_count_and_tied_weights(self):
        with torch.device("meta"):
            model = WilburtGPT(ModelConfig.from_json("v6/configs/baseline.json"))
        self.assertEqual(model.parameter_count(), 88_099_584)
        self.assertIs(model.embedding.weight, model.lm_head.weight)

    def test_causal_prefix_is_unchanged(self):
        model = WilburtGPT(tiny_config()).eval()
        first = torch.randint(0, 128, (2, 12))
        second = first.clone()
        second[:, 6:] = (second[:, 6:] + 1) % 128
        with torch.no_grad():
            a, _ = model(first)
            b, _ = model(second)
            prefix, _ = model(first[:, :6])
        torch.testing.assert_close(a[:, :6], b[:, :6])
        torch.testing.assert_close(a[:, :6], prefix, atol=1e-6, rtol=1e-5)

    def test_loss_and_backward(self):
        model = WilburtGPT(tiny_config())
        tokens = torch.randint(0, 128, (2, 9))
        logits, loss = model(tokens[:, :-1], tokens[:, 1:])
        self.assertEqual(logits.shape, (2, 8, 128))
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                            for p in model.parameters()))

    def test_ignored_targets_and_context_limits(self):
        model = WilburtGPT(tiny_config())
        tokens = torch.randint(0, 128, (1, 4))
        targets = tokens.clone()
        targets[:, 0] = -100
        _, loss = model(tokens, targets)
        self.assertTrue(torch.isfinite(loss))
        with self.assertRaises(ValueError):
            model(torch.zeros(1, 17, dtype=torch.long))
        with self.assertRaises(ValueError):
            model(tokens, targets[:, :2])

    def test_rotary_preserves_norm(self):
        rope = RotaryEmbedding(8, 16, 10000.0)
        x = torch.randn(2, 4, 10, 8)
        torch.testing.assert_close(rope(x).square().sum(-1), x.square().sum(-1))

    def test_invalid_configs(self):
        for overrides in ({"d_model": 31}, {"n_kv_heads": 3}, {"d_model": 12, "n_heads": 4},
                          {"dropout": 1.0}, {"n_layers": 0}):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                tiny_config(**overrides)


if __name__ == "__main__":
    unittest.main()
