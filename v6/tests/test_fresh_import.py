import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from v6.import_fineweb_continuation import write_fresh


class FreshImportTests(unittest.TestCase):
    def test_excludes_prior_and_duplicate_normalized_text(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prior = root / "prior"
            prior.mkdir()
            (prior / "manifest.json").write_text("{}")
            key = hashlib.sha256("old".encode()).hexdigest()
            for split in ("train", "validation", "test"):
                (prior / f"{split}.jsonl").write_text(json.dumps({"id": key}) + "\n")
            records = [{"text": text} for text in (" old ", "new", " new ", "next")]
            report = write_fresh(records, prior, root / "fresh.jsonl", 2)
            self.assertEqual(report["skipped"], 2)
            rows = [json.loads(line) for line in (root / "fresh.jsonl").read_text().splitlines()]
            self.assertEqual([row["text"] for row in rows], ["new", "next"])


if __name__ == "__main__":
    unittest.main()
