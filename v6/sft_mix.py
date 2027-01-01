"""Combine verified SFT datasets without changing their train/validation splits."""
import argparse
import json
import os
from pathlib import Path
import tempfile

from .tokenizer_experiment import sha256_file


def prepare(sources, output):
    output = Path(output).absolute()
    if output.exists():
        raise FileExistsError(output)
    if not sources or len({name for name, _ in sources}) != len(sources):
        raise ValueError("Provide uniquely named sources")
    manifests = [(name, Path(root), json.loads((Path(root) / "manifest.json").read_text()))
                 for name, root in sources]
    tokenizers = {m["tokenizer_sha256"] for _, _, m in manifests}
    if len(tokenizers) != 1:
        raise ValueError("Tokenizer mismatch")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".mix-") as temp:
        stage = Path(temp) / "data"
        stage.mkdir()
        counts = {}
        for split in ("train", "validation"):
            target = stage / f"{split}.jsonl"
            examples = tokens = supervised = 0
            with target.open("w") as out:
                for name, root, manifest in manifests:
                    path = root / f"{split}.jsonl"
                    if sha256_file(path) != manifest["splits"][split]["sha256"]:
                        raise ValueError(f"{name} {split} hash mismatch")
                    with path.open() as inp:
                        for line in inp:
                            row = json.loads(line)
                            row["id"] = name + ":" + str(row["id"])
                            out.write(json.dumps(row, separators=(",", ":")) + "\n")
                    stats = manifest["splits"][split]
                    examples += stats["examples"]
                    tokens += stats["tokens"]
                    supervised += stats["supervised_tokens"]
            counts[split] = {"examples": examples, "tokens": tokens, "supervised_tokens": supervised,
                             "sha256": sha256_file(target)}
        manifest = {"format_version": 1, "tokenizer_sha256": next(iter(tokenizers)),
                    "max_tokens": min(m["max_tokens"] for _, _, m in manifests),
                    "selection": "concatenation, original splits preserved; shuffled by training",
                    "sources": {name: {"manifest_sha256": sha256_file(root / "manifest.json")}
                                for name, root, _ in manifests}, "splits": counts}
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        os.rename(stage, output)
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", action="append", required=True, help="NAME=PATH")
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    sources = [item.split("=", 1) for item in args.source]
    print(json.dumps(prepare(sources, args.output), indent=2))


if __name__ == "__main__":
    main()
