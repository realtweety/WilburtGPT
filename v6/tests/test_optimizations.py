from dataclasses import asdict, replace
import importlib.util
from pathlib import Path
import tempfile
import unittest

if not all(importlib.util.find_spec(x) for x in ("torch", "numpy")):
    raise unittest.SkipTest("Training dependencies are not installed")

import torch
from v6.model import ModelConfig, WilburtGPT
from v6.train import TrainConfig, compatible_training_config, run_training
from v6.tests.test_training import make_streams
from v6.experiments.gpu_optimization.migrate import migrate


class OptimizationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_native_gqa_forward_backward_and_causality(self):
        torch.manual_seed(3)
        c = ModelConfig(vocab_size=64, context_length=16, n_layers=2, d_model=32,
                        n_heads=4, n_kv_heads=2, d_ff=64, dropout=0.2)
        m = WilburtGPT(c).eval()  # Dropout disabled for exact comparison.
        x = torch.randint(64, (2, 9))
        a, loss = m(x[:, :-1], x[:, 1:])
        loss.backward()
        grads = [p.grad.clone() for p in m.parameters()]
        m.zero_grad(set_to_none=True)
        m.set_native_gqa(True)
        b, other = m(x[:, :-1], x[:, 1:])
        other.backward()
        torch.testing.assert_close(a, b, atol=2e-6, rtol=2e-5)
        for ref, p in zip(grads, m.parameters()):
            torch.testing.assert_close(ref, p.grad, atol=2e-6, rtol=2e-4)
        changed = x[:, :-1].clone()
        changed[:, 4:] = (changed[:, 4:] + 1) % 64
        torch.testing.assert_close(m(changed)[0][:, :4], b[:, :4], atol=2e-6, rtol=2e-5)
        m.train()
        self.assertTrue(torch.isfinite(m(x[:, :-1], x[:, 1:])[1]))

    def test_resume_microbatch_preserves_updates_and_validation_budget(self):
        model = ModelConfig(vocab_size=64, context_length=16, n_layers=1, d_model=32,
                            n_heads=4, n_kv_heads=2, d_ff=64)
        cfg = TrainConfig(steps=6, batch_size=2, grad_accum=4, sequence_length=8,
                          warmup_steps=1, eval_interval=3, eval_batches=2, save_interval=3,
                          device="cpu", precision="fp32", sampling_mode="shuffled")
        larger = replace(cfg, batch_size=4, grad_accum=2)
        self.assertTrue(compatible_training_config(asdict(cfg), larger))
        self.assertFalse(compatible_training_config(asdict(cfg), replace(larger, seed=9)))
        self.assertFalse(compatible_training_config(asdict(cfg), replace(larger, grad_accum=1)))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            make_streams(root / "data")
            run_training(model, cfg, root / "data", root / "full")
            run_training(model, cfg, root / "data", root / "split", stop_after=3)
            run_training(model, larger, root / "data", root / "split", resume=True)
            a = torch.load(root / "full/last.pt", weights_only=True)
            b = torch.load(root / "split/last.pt", weights_only=True)
            self.assertEqual(a["window_position"], b["window_position"])
            self.assertEqual(b["window_position"], 6 * 8)
            self.assertEqual(b["eval_sequences"], 4)
            for name in a["model"]:
                torch.testing.assert_close(a["model"][name], b["model"][name], atol=2e-6, rtol=2e-4)
            for sa, sb in zip(a["optimizer"]["state"].values(), b["optimizer"]["state"].values()):
                for key in sa:
                    torch.testing.assert_close(sa[key], sb[key], atol=2e-6, rtol=3e-4)

    def test_explicit_migration_rejects_unrelated_changes(self):
        model = ModelConfig(vocab_size=64, context_length=16, n_layers=1, d_model=32,
                            n_heads=4, n_kv_heads=2, d_ff=64)
        cfg = TrainConfig(steps=4, batch_size=2, grad_accum=2, sequence_length=8,
                          warmup_steps=1, eval_interval=2, eval_batches=1, save_interval=2,
                          device="cpu", precision="fp32", sampling_mode="shuffled")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            make_streams(root / "data")
            run_training(model, cfg, root / "data", root / "source", stop_after=2)
            with self.assertRaises(ValueError):
                migrate(root / "source/last.pt", root / "bad", replace(cfg, seed=4))
            target = replace(cfg, batch_size=4, grad_accum=1)
            self.assertEqual(migrate(root / "source/last.pt", root / "target", target), 2)
            run_training(model, target, root / "data", root / "target", resume=True)
            self.assertTrue((root / "source/last.pt").is_file())


if __name__ == "__main__":
    unittest.main()
