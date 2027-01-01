import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from v6.prepare_corpus import prepare_corpus
from v6.tokenizer_experiment import run_experiment, sha256_file


class TokenizerExperimentTests(unittest.TestCase):
    def test_rejects_modified_split(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "input.jsonl"
            source.write_text('{"text":"Hello world"}\n', encoding="utf-8")
            prepare_corpus(source, root / "corpus", "test")
            (root / "corpus" / "train.jsonl").write_text("changed", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "train split"):
                run_experiment(root / "corpus", root / "output", [300])
            self.assertFalse((root / "output").exists())

    @unittest.skipUnless(importlib.util.find_spec("tokenizers"), "tokenizers is not installed")
    def test_small_experiment(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "input.jsonl"
            source.write_text(
                "".join(json.dumps({"text": f"Document {i}: café and tea."}) + "\n" for i in range(100)),
                encoding="utf-8",
            )
            prepare_corpus(source, root / "corpus", "test")
            report = run_experiment(root / "corpus", root / "output", [300])
            result = report["results"][0]
            self.assertEqual(result["roundtrip_mismatches"], 0)
            self.assertEqual(result["unknown_tokens"], 0)
            self.assertEqual(result["tokenizer_sha256"], sha256_file(root / "output" / "bpe_300.json"))


if __name__ == "__main__":
    unittest.main()
