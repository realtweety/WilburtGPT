from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

try:
    import numpy as np
    import torch
except ImportError:
    raise unittest.SkipTest("Training dependencies are not installed")

from v6.model import ModelConfig
from v6.tokenizer_experiment import sha256_file
from v6.train import TrainConfig, TokenStreams, learning_rate, run_training


def make_streams(root):
    root.mkdir()
    rng = np.random.default_rng(12)
    manifest = {"format_version": 1, "dtype": "<u2", "vocab_size": 64, "splits": {}}
    for split in ("train", "validation"):
        data = rng.integers(0, 64, size=512, dtype=np.uint16).astype("<u2")
        path = root / f"{split}.bin"
        data.tofile(path)
        manifest["splits"][split] = {"tokens": len(data), "sha256": sha256_file(path)}
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_schedule(self):
        config = TrainConfig(steps=5, warmup_steps=2)
        self.assertAlmostEqual(learning_rate(0, config), config.learning_rate / 2)
        self.assertAlmostEqual(learning_rate(2, config), config.learning_rate)
        self.assertAlmostEqual(learning_rate(4, config), config.min_learning_rate)

    def test_resume_matches_uninterrupted_training(self):
        model_config = ModelConfig(vocab_size=64, context_length=16, n_layers=2,
                                   d_model=32, n_heads=4, n_kv_heads=2, d_ff=64, dropout=0.1)
        config = TrainConfig(steps=4, batch_size=2, sequence_length=8, grad_accum=2,
                             warmup_steps=1, eval_interval=2, eval_batches=1,
                             save_interval=2, device="cpu", precision="fp32")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            make_streams(root / "data")
            run_training(model_config, config, root / "data", root / "full")
            run_training(model_config, config, root / "data", root / "split", stop_after=2)
            run_training(model_config, config, root / "data", root / "split", resume=True)
            full = torch.load(root / "full" / "last.pt", weights_only=True)
            resumed = torch.load(root / "split" / "last.pt", weights_only=True)
            self.assertEqual(full["step"], resumed["step"])
            for name in full["model"]:
                torch.testing.assert_close(full["model"][name], resumed["model"][name], rtol=0, atol=0)
            torch.testing.assert_close(full["sampler_rng"], resumed["sampler_rng"], rtol=0, atol=0)
            with self.assertRaisesRegex(ValueError, "mismatch"):
                run_training(model_config, replace(config, seed=43), root / "data", root / "split", resume=True)

    def test_rejects_modified_data(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            make_streams(root / "data")
            (root / "data" / "train.bin").write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                TokenStreams(root / "data", 64, 8)

    def test_weight_initialization_and_resume(self):
        mc = ModelConfig(vocab_size=64, context_length=16, n_layers=1,
                         d_model=32, n_heads=4, n_kv_heads=2, d_ff=64)
        cfg = TrainConfig(steps=4, batch_size=2, sequence_length=8, grad_accum=1,
                          warmup_steps=1, eval_interval=2, eval_batches=1,
                          save_interval=2, device="cpu", precision="fp32")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            make_streams(root / "data")
            manifest = root / "data/manifest.json"
            obj = json.loads(manifest.read_text())
            obj["tokenizer_sha256"] = "fixture"
            manifest.write_text(json.dumps(obj))
            run_training(mc, cfg, root / "data", root / "original")
            run_training(mc, cfg, root / "data", root / "new", stop_after=2,
                         init_checkpoint=root / "original/last.pt", init_manifest=manifest)
            run_training(mc, cfg, root / "data", root / "new", resume=True)
            state = torch.load(root / "new/last.pt", weights_only=True)
            self.assertEqual(state["initialization"]["manifest_sha256"], sha256_file(manifest))
            with self.assertRaisesRegex(ValueError, "cannot be combined"):
                run_training(mc, cfg, root / "data", root / "bad", resume=True,
                             init_checkpoint=root / "original/last.pt", init_manifest=manifest)


if __name__ == "__main__":
    unittest.main()
