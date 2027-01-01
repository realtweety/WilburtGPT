"""Prepare a deterministic, document-level corpus from local JSONL text."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import unicodedata


SPLITS = ("train", "validation", "test")


def normalize_text(text):
    """Preserve internal whitespace while standardizing Unicode and line endings."""
    return unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n")).strip()


def choose_split(document_hash, seed):
    digest = hashlib.sha256(f"{seed}:{document_hash}".encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:8], "big") % 100
    return "train" if bucket < 90 else "validation" if bucket < 95 else "test"


def prepare_corpus(input_path, output_path, source, seed=42):
    input_path = Path(input_path)
    output_path = Path(output_path).absolute()
    if output_path.exists():
        raise FileExistsError(f"Output already exists: {output_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    input_hash = hashlib.sha256()
    counts = {split: {"documents": 0, "characters": 0} for split in SPLITS}
    skipped = {"empty": 0, "duplicate": 0}

    # Build beside the destination so a failed run leaves no partial corpus.
    with tempfile.TemporaryDirectory(dir=output_path.parent, prefix=".corpus-") as temp:
        staging = Path(temp) / "corpus"
        staging.mkdir()
        database = Path(temp) / "seen.sqlite"
        connection = sqlite3.connect(database)
        outputs = {}
        try:
            connection.execute("CREATE TABLE seen (hash TEXT PRIMARY KEY)")
            for split in SPLITS:
                outputs[split] = (staging / f"{split}.jsonl").open("wb")
            with input_path.open("rb") as source_file:
                for line_number, raw in enumerate(source_file, 1):
                    input_hash.update(raw)
                    try:
                        record = json.loads(raw.decode("utf-8"))
                        if not isinstance(record, dict) or not isinstance(record.get("text"), str):
                            raise ValueError("expected an object with a string 'text' field")
                        text = normalize_text(record["text"])
                        encoded = text.encode("utf-8")
                    except (ValueError, UnicodeError) as error:
                        raise ValueError(f"Invalid input at line {line_number}: {error}") from error
                    if not text:
                        skipped["empty"] += 1
                        continue
                    document_hash = hashlib.sha256(encoded).hexdigest()
                    cursor = connection.execute(
                        "INSERT OR IGNORE INTO seen VALUES (?)", (document_hash,)
                    )
                    if cursor.rowcount == 0:
                        skipped["duplicate"] += 1
                        continue
                    split = choose_split(document_hash, seed)
                    line = json.dumps(
                        {"id": document_hash, "text": text}, ensure_ascii=False
                    ).encode("utf-8") + b"\n"
                    outputs[split].write(line)
                    counts[split]["documents"] += 1
                    counts[split]["characters"] += len(text)
        finally:
            for output in outputs.values():
                output.close()
            connection.close()

        if not any(count["documents"] for count in counts.values()):
            raise ValueError("No nonempty documents found")

        for split in SPLITS:
            digest = hashlib.sha256()
            with (staging / f"{split}.jsonl").open("rb") as split_file:
                for chunk in iter(lambda: split_file.read(1024 * 1024), b""):
                    digest.update(chunk)
            counts[split]["sha256"] = digest.hexdigest()
        manifest = {
            "format_version": 1,
            "source": source,
            "input_sha256": input_hash.hexdigest(),
            "seed": seed,
            "split_percentages": {"train": 90, "validation": 5, "test": 5},
            "normalization": "NFC, LF line endings, strip outer whitespace",
            "deduplication": "SHA-256 of normalized text",
            "splits": counts,
            "skipped": skipped,
        }
        (staging / "manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        os.rename(staging, output_path)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="UTF-8 JSONL with a text field")
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    parser.add_argument("--source", required=True, help="Source and version description")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    try:
        manifest = prepare_corpus(args.input, args.output, args.source, args.seed)
    except (OSError, ValueError, sqlite3.Error) as error:
        parser.exit(1, f"Error: {error}\n")
    print(json.dumps(manifest["splits"], indent=2))


if __name__ == "__main__":
    main()
