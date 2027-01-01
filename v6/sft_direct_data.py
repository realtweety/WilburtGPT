"""Filter SFT data to short first-turn answers, preserving original splits."""
import argparse
import json
import os
from pathlib import Path
import re
import tempfile

from tokenizers import Tokenizer
from .tokenizer_experiment import sha256_file


def prepare(source, tokenizer_path, output):
    source, output = Path(source), Path(output).absolute()
    if output.exists():
        raise FileExistsError(output)
    original = json.loads((source / "manifest.json").read_text())
    if sha256_file(tokenizer_path) != original["tokenizer_sha256"]:
        raise ValueError("Tokenizer mismatch")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    eos = tokenizer.token_to_id("<|eos|>")
    output.parent.mkdir(parents=True, exist_ok=True)
    counts = {}
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".direct-") as temp:
        stage = Path(temp) / "data"
        stage.mkdir()
        for split in ("train", "validation"):
            path = source / f"{split}.jsonl"
            if sha256_file(path) != original["splits"][split]["sha256"]:
                raise ValueError("Source hash mismatch")
            count = tokens = supervised = 0
            target = stage / f"{split}.jsonl"
            with path.open() as inp, target.open("w") as out:
                for line in inp:
                    row = json.loads(line)
                    start = next((i for i, v in enumerate(row["labels"]) if v != -100), None)
                    if start is None:
                        continue
                    end = next((i + 1 for i in range(start, len(row["ids"]))
                                if row["ids"][i] == eos), None)
                    if end is None or not 4 <= end - start <= 120:
                        continue
                    answer = tokenizer.decode(row["ids"][start:end], skip_special_tokens=True)
                    if re.search(r"\b(?:as an ai|as a language model|personal experience|"
                                 r"i (?:do not|don't) have (?:personal|access|the ability))\b",
                                 answer, re.I):
                        continue
                    row = {"id": row["id"], "ids": row["ids"][:end], "labels": row["labels"][:end]}
                    out.write(json.dumps(row, separators=(",", ":")) + "\n")
                    count += 1
                    tokens += end
                    supervised += end - start
            if not count:
                raise ValueError("Empty filtered split")
            counts[split] = {"examples": count, "tokens": tokens, "supervised_tokens": supervised,
                             "sha256": sha256_file(target)}
        manifest = {**original, "parent_manifest_sha256": sha256_file(source / "manifest.json"),
                    "selection": "first assistant turn, 4–120 tokens, generic disclaimer filter",
                    "splits": counts}
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        os.rename(stage, output)
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", required=True, type=Path)
    p.add_argument("--tokenizer", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    print(json.dumps(prepare(args.source, args.tokenizer, args.output), indent=2))


if __name__ == "__main__":
    main()
