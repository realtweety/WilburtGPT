import json
from pathlib import Path
import tempfile
import unittest

from v6.sft_mix import prepare
from v6.tokenizer_experiment import sha256_file


class SFTMixTests(unittest.TestCase):
    def test_preserves_splits_and_checks_hashes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sources = []
            for name in ("a", "b"):
                directory = root / name
                directory.mkdir()
                manifest = {"tokenizer_sha256": "fixture", "max_tokens": 9, "splits": {}}
                for split in ("train", "validation"):
                    path = directory / (split + ".jsonl")
                    path.write_text(json.dumps({"id": split, "ids": [1, 2],
                                                "labels": [-100, 2]}) + "\n")
                    manifest["splits"][split] = {"examples": 1, "tokens": 2,
                        "supervised_tokens": 1, "sha256": sha256_file(path)}
                (directory / "manifest.json").write_text(json.dumps(manifest))
                sources.append((name, directory))
            result = prepare(sources, root / "mixed")
            self.assertEqual(result["splits"]["train"]["examples"], 2)
            rows = [json.loads(line) for line in (root / "mixed/train.jsonl").read_text().splitlines()]
            self.assertEqual([r["id"] for r in rows], ["a:train", "b:train"])
            (root / "b/train.jsonl").write_text("corrupt")
            with self.assertRaises(ValueError):
                prepare(sources, root / "invalid")
            self.assertFalse((root / "invalid").exists())


if __name__ == "__main__":
    unittest.main()
