"""Stream a bounded FineWeb-Edu slice into local JSONL."""
import argparse
import hashlib
import importlib.metadata
import itertools
import json
import os
from pathlib import Path
import tempfile
import time

DATASET = "HuggingFaceFW/fineweb-edu"
CONFIG = "sample-10BT"
REVISION = "fc9850dff5e2d0f8f776efe41b24a1c49556cfc5"


def write_slice(records, output, limit):
    """Write at most limit documents. Keep source metadata for local auditing."""
    if limit < 1:
        raise ValueError("limit must be positive")
    output = Path(output)
    manifest_path = output.with_suffix(output.suffix + ".manifest.json")
    if output.exists() or manifest_path.exists():
        raise FileExistsError(f"Output or manifest already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    count = 0
    started = time.monotonic()
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".import-") as temp:
        staged = Path(temp) / "slice.jsonl"
        with staged.open("wb") as stream:
            for record in itertools.islice(records, limit):
                if not isinstance(record.get("text"), str) or not record["text"].strip():
                    raise ValueError(f"Invalid text at document {count + 1}")
                row = {key: record[key] for key in ("text", "id", "url") if key in record}
                line = (json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8")
                stream.write(line)
                digest.update(line)
                count += 1
                if count % 100_000 == 0:
                    print(f"Imported {count:,} documents in {time.monotonic() - started:.1f}s", flush=True)
        if not count:
            raise ValueError("Dataset stream was empty")
        manifest = {
            "dataset": DATASET,
            "config": CONFIG,
            "revision": REVISION,
            "split": "train",
            "selection": "first documents in upstream streaming order",
            "limit": limit,
            "documents": count,
            "sha256": digest.hexdigest(),
            "license_as_declared": "ODC-BY-1.0",
            "datasets_version": importlib.metadata.version("datasets"),
        }
        staged_manifest = Path(temp) / "manifest.json"
        staged_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        os.link(staged, output)
        try:
            os.link(staged_manifest, manifest_path)
        except OSError:
            output.unlink()
            raise
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=2000)
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")
    from datasets import load_dataset

    records = load_dataset(DATASET, CONFIG, split="train", streaming=True, revision=REVISION)
    print(json.dumps(write_slice(records, args.output, args.limit), indent=2))


if __name__ == "__main__":
    main()
