import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from v6.prepare_corpus import choose_split, normalize_text, prepare_corpus


class CorpusTests(unittest.TestCase):
    def test_normalization_and_stable_assignment(self):
        self.assertEqual(normalize_text("  cafe\u0301\r\nnext  "), "café\nnext")
        self.assertEqual(choose_split("abc", 42), choose_split("abc", 42))

    def test_reproducible_deduplicated_corpus(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "input.jsonl"
            source.write_text(
                '\n'.join(json.dumps({"text": text}) for text in ["Hello", " Hello ", "", "World"]),
                encoding="utf-8",
            )
            first = prepare_corpus(source, root / "first", "fixture")
            second = prepare_corpus(source, root / "second", "fixture")
            self.assertEqual(first, second)
            self.assertEqual(first["skipped"], {"empty": 1, "duplicate": 1})
            self.assertEqual(sum(s["documents"] for s in first["splits"].values()), 2)
            for split, stats in first["splits"].items():
                data = (root / "first" / f"{split}.jsonl").read_bytes()
                self.assertEqual(hashlib.sha256(data).hexdigest(), stats["sha256"])
                self.assertEqual(data, (root / "second" / f"{split}.jsonl").read_bytes())
            with self.assertRaises(FileExistsError):
                prepare_corpus(source, root / "first", "fixture")

    def test_invalid_input_leaves_no_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "input.jsonl"
            source.write_text('{"text":"valid"}\n{"text":3}\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "line 2"):
                prepare_corpus(source, root / "output", "fixture")
            self.assertFalse((root / "output").exists())

    def test_empty_input(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "input.jsonl"
            source.write_text('{"text":"  "}\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "No nonempty"):
                prepare_corpus(source, root / "output", "fixture")


if __name__ == "__main__":
    unittest.main()
