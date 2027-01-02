"""Import the next non-overlapping FineWeb-Edu slice after v6's two slices."""
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import tempfile

from v6.import_fineweb import DATASET, CONFIG, REVISION
from v6.prepare_corpus import normalize_text
from v6.tokenizer_experiment import sha256_file

OFFSET = 2_054_023


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prior", action="append", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--documents", type=int, default=200000)
    a = p.parse_args()
    out = a.output.absolute()
    meta = out.with_suffix(out.suffix + ".manifest.json")
    if out.exists() or meta.exists() or a.documents < 1:
        p.error("Use a new output and a positive document count")
    seen = set()
    for root in a.prior:
        for split in ("train", "validation", "test"):
            with (root / (split + ".jsonl")).open() as f:
                for line in f:
                    seen.add(json.loads(line)["id"])
    from datasets import load_dataset
    source = load_dataset(DATASET, CONFIG, split="train", streaming=True, revision=REVISION)
    out.parent.mkdir(parents=True, exist_ok=True)
    count = skipped = 0
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".v7-fw-") as tmp:
        stage = Path(tmp) / "data.jsonl"
        with stage.open("w", encoding="utf-8") as f:
            for row in itertools.islice(source, OFFSET, None):
                text = normalize_text(row["text"])
                key = hashlib.sha256(text.encode()).hexdigest()
                if not text or key in seen:
                    skipped += 1
                    continue
                seen.add(key)
                f.write(json.dumps({"id": key, "text": text}, ensure_ascii=False) + "\n")
                count += 1
                if count % 50000 == 0:
                    print(f"Imported {count:,} documents", flush=True)
                if count == a.documents:
                    break
        if count != a.documents:
            raise ValueError("Source exhausted")
        manifest = {"dataset": DATASET, "config": CONFIG, "revision": REVISION,
                    "offset": OFFSET, "documents": count, "skipped": skipped,
                    "prior_manifests": [sha256_file(r / "manifest.json") for r in a.prior],
                    "sha256": sha256_file(stage), "license_as_declared": "ODC-BY-1.0"}
        staged_meta = Path(tmp) / "manifest.json"
        staged_meta.write_text(json.dumps(manifest, indent=2) + "\n")
        os.link(stage, out)
        try:
            os.link(staged_meta, meta)
        except OSError:
            out.unlink()
            raise
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
