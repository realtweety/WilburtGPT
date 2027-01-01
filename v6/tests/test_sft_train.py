import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

if not importlib.util.find_spec("torch"):
    raise unittest.SkipTest("PyTorch unavailable")

import torch
from dataclasses import asdict
from v6.model import ModelConfig, WilburtGPT
from v6.sft_train import SFTConfig, train
from v6.tokenizer_experiment import sha256_file


class SFTTrainingTests(unittest.TestCase):
    def test_resume_matches(self):
        old = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                data = root / "data"
                data.mkdir()
                manifest = {"max_tokens": 9, "tokenizer_sha256": "fixture", "splits": {}}
                for split in ("train", "validation"):
                    path = data / f"{split}.jsonl"
                    rows = [{"ids": [2, 4+i%4, 8, 9, 3], "labels": [-100, -100, 8, 9, 3]}
                            for i in range(12)]
                    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
                    manifest["splits"][split] = {"sha256": sha256_file(path)}
                (data / "manifest.json").write_text(json.dumps(manifest))
                mc = ModelConfig(vocab_size=16, context_length=8, n_layers=1, d_model=16,
                                 n_heads=2, n_kv_heads=1, d_ff=32)
                base = root / "base.pt"
                torch.save({"model_config": asdict(mc), "model": WilburtGPT(mc).state_dict()}, base)
                cfg = SFTConfig(batch_size=2, sequence_length=8, epochs=1, warmup_steps=1,
                                eval_interval=2, eval_batches=2, device="cpu", precision="fp32")
                train(base, data, root / "full", cfg)
                train(base, data, root / "split", cfg, stop_after=2)
                train(base, data, root / "split", cfg, resume=True)
                a = torch.load(root / "full/last.pt", weights_only=True)
                b = torch.load(root / "split/last.pt", weights_only=True)
                self.assertEqual(a["step"], b["step"])
                for name in a["model"]:
                    torch.testing.assert_close(a["model"][name], b["model"][name], rtol=0, atol=0)
        finally:
            torch.set_num_threads(old)


if __name__ == "__main__":
    unittest.main()
