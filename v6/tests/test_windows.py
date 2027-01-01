import importlib.util
from pathlib import Path
import tempfile
import unittest

if not all(importlib.util.find_spec(name) for name in ("torch", "numpy")):
    raise unittest.SkipTest("Training dependencies are not installed")

import torch
from v6.model import ModelConfig
from v6.train import ShuffledWindows, TrainConfig, run_training
from v6.tests.test_training import make_streams


class WindowTests(unittest.TestCase):
    def test_epoch_coverage_and_position_restore(self):
        sampler = ShuffledWindows(42, 8, 7)
        first = sampler.next_starts(5)
        self.assertEqual(sorted(first.tolist()), [0, 8, 16, 24, 32])
        restored = ShuffledWindows(42, 8, 7, position=5)
        torch.testing.assert_close(sampler.next_starts(8), restored.next_starts(8))
        self.assertEqual(sampler.position, 13)

    def test_resume_across_epoch(self):
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            model = ModelConfig(vocab_size=64, context_length=16, n_layers=1,
                                d_model=32, n_heads=4, n_kv_heads=2, d_ff=64, dropout=0.1)
            config = TrainConfig(steps=20, batch_size=2, sequence_length=8, grad_accum=2,
                                 warmup_steps=2, eval_interval=20, eval_batches=1,
                                 save_interval=20, device="cpu", precision="fp32",
                                 sampling_mode="shuffled")
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                make_streams(root / "data")
                run_training(model, config, root / "data", root / "full")
                run_training(model, config, root / "data", root / "split", stop_after=12)
                run_training(model, config, root / "data", root / "split", resume=True)
                a = torch.load(root / "full" / "last.pt", weights_only=True)
                b = torch.load(root / "split" / "last.pt", weights_only=True)
                self.assertEqual(b["window_position"], 80)
                for name in a["model"]:
                    torch.testing.assert_close(a["model"][name], b["model"][name], rtol=0, atol=0)
        finally:
            torch.set_num_threads(previous_threads)


if __name__ == "__main__":
    unittest.main()
