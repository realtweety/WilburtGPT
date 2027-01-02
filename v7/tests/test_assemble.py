import json
from pathlib import Path
import tempfile
import unittest

from v6.tokenizer_experiment import sha256_file
from v7.assemble import assemble


class AssemblyTests(unittest.TestCase):
    def test_quotas_and_hash_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sources = []
            for i in range(2):
                p = root / str(i)
                p.mkdir()
                manifest = {"dtype": "<u2", "vocab_size": 16, "tokenizer_sha256": "test", "splits": {}}
                for split in ("train", "validation"):
                    f = p / (split + ".bin")
                    f.write_bytes(bytes([i + 1, 0]) * 20)
                    manifest["splits"][split] = {"tokens": 20, "sha256": sha256_file(f)}
                (p / "manifest.json").write_text(json.dumps(manifest))
                sources.append(p)
            result = assemble(sources[:1], sources[1], root / "out", train=16, validation=8)
            self.assertEqual(result["splits"]["train"]["tokens"], 17)
            self.assertEqual(result["splits"]["validation"]["tokens"], 8)
            self.assertEqual((root / "out/train.bin").stat().st_size, 34)
            (sources[0] / "train.bin").write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "Hash mismatch"):
                assemble(sources[:1], sources[1], root / "bad", train=16, validation=8)


if __name__ == "__main__":
    unittest.main()
