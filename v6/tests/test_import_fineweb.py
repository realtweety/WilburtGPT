import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from v6.import_fineweb import write_slice


class ImportTests(unittest.TestCase):
    @patch("v6.import_fineweb.importlib.metadata.version", return_value="test")
    def test_bounded_slice_and_manifest(self, _version):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "slice.jsonl"
            records = ({"text": str(i), "id": str(i), "url": "example"} for i in range(10))
            manifest = write_slice(records, path, 2)
            self.assertEqual(manifest["documents"], 2)
            self.assertEqual(next(records)["text"], "2")
            self.assertEqual(len(path.read_text(encoding="utf-8").splitlines()), 2)
            saved = json.loads(path.with_suffix(".jsonl.manifest.json").read_text())
            self.assertEqual(saved, manifest)
            with self.assertRaises(FileExistsError):
                write_slice([], path, 1)

    @patch("v6.import_fineweb.importlib.metadata.version", return_value="test")
    def test_invalid_slice_does_not_publish(self, _version):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "slice.jsonl"
            with self.assertRaises(ValueError):
                write_slice([{"text": "ok"}, {"text": ""}], path, 2)
            self.assertFalse(path.exists())
