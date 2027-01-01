"""Import fresh FineWeb-Edu documents after the original pinned training slice."""
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import tempfile

from .import_fineweb import CONFIG, DATASET, REVISION
from .prepare_corpus import normalize_text
from .tokenizer_experiment import sha256_file


def write_fresh(records, prior_splits, output, limit):
    output = Path(output).absolute()
    manifest_path = output.with_suffix(output.suffix + ".manifest.json")
    if output.exists() or manifest_path.exists():
        raise FileExistsError(output)
    if limit < 1:
        raise ValueError("Limit must be positive")
    # Original split IDs are SHA-256 hashes of normalized text.
    seen = set()
    for split in ("train", "validation", "test"):
        with (Path(prior_splits) / f"{split}.jsonl").open() as inp:
            for line in inp:
                seen.add(json.loads(line)["id"])
    output.parent.mkdir(parents=True, exist_ok=True)
    count = skipped = 0
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".fresh-") as temp:
        stage = Path(temp) / "data.jsonl"
        with stage.open("w", encoding="utf-8") as out:
            for record in records:
                text = normalize_text(record["text"])
                key = hashlib.sha256(text.encode()).hexdigest()
                if not text or key in seen:
                    skipped += 1
                    continue
                seen.add(key)
                out.write(json.dumps({"id": key, "text": text}, ensure_ascii=False) + "\n")
                count += 1
                if count % 50000 == 0:
                    print(f"Imported {count:,} fresh documents", flush=True)
                if count == limit:
                    break
        if count != limit:
            raise ValueError(f"Stream exhausted after {count} fresh documents")
        manifest = {"dataset": DATASET, "config": CONFIG, "revision": REVISION,
                    "selection": "stream after original 1,800,000 documents, exact normalized deduplication",
                    "prior_split_manifest_sha256": sha256_file(Path(prior_splits) / "manifest.json"),
                    "documents": count, "skipped": skipped, "sha256": sha256_file(stage),
                    "license_as_declared": "ODC-BY-1.0"}
        staged_manifest = Path(temp) / "manifest.json"
        staged_manifest.write_text(json.dumps(manifest, indent=2) + "\n")
        os.link(stage, output)
        try:
            os.link(staged_manifest, manifest_path)
        except OSError:
            output.unlink()
            raise
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prior-splits", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--limit", type=int, default=250000)
    args = p.parse_args()
    from datasets import load_dataset
    records = load_dataset(DATASET, CONFIG, split="train", streaming=True, revision=REVISION)
    records = itertools.islice(records, 1800000, None)
    print(json.dumps(write_fresh(records, args.prior_splits, args.output, args.limit), indent=2))


if __name__ == "__main__":
    main()
