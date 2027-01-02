"""Assemble verified packed streams into a 75/25 token mixture."""
import argparse
import json
import os
from pathlib import Path
import tempfile

from v6.tokenizer_experiment import sha256_file

TRAIN = 3_000_000_000
VALIDATION = 10_000_000


def assemble(fineweb, cosmopedia, output, train=TRAIN, validation=VALIDATION):
    output = Path(output).absolute()
    if output.exists() or train % 4 or validation % 4:
        raise ValueError("Use a new output and token budgets divisible by four")
    roots = [Path(p) for p in [*fineweb, cosmopedia]]
    manifests = [json.loads((p / "manifest.json").read_text()) for p in roots]
    hashes = {m["tokenizer_sha256"] for m in manifests}
    if len(hashes) != 1 or any(m["dtype"] != "<u2" for m in manifests):
        raise ValueError("Incompatible token streams")
    for root, manifest in zip(roots, manifests):
        for split in ("train", "validation"):
            if sha256_file(root / (split + ".bin")) != manifest["splits"][split]["sha256"]:
                raise ValueError(f"Hash mismatch: {root} {split}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".mix-") as tmp:
        stage = Path(tmp) / "tokens"
        stage.mkdir()
        splits = {}
        for split, budget in (("train", train), ("validation", validation)):
            # One extra training token provides the final next-token target.
            quotas = [("fineweb", budget * 3 // 4), ("cosmopedia", budget // 4)]
            if split == "train":
                quotas[-1] = ("cosmopedia", quotas[-1][1] + 1)
            used = []
            target = stage / (split + ".bin")
            with target.open("wb") as out:
                for group, remaining in quotas:
                    indices = range(len(fineweb)) if group == "fineweb" else [len(fineweb)]
                    for i in indices:
                        take = min(remaining, manifests[i]["splits"][split]["tokens"])
                        if not take:
                            continue
                        with (roots[i] / (split + ".bin")).open("rb") as inp:
                            left = take * 2
                            while left:
                                chunk = inp.read(min(left, 8 * 1024 * 1024))
                                if not chunk:
                                    raise ValueError("Truncated source")
                                out.write(chunk)
                                left -= len(chunk)
                        used.append({"source": str(roots[i]), "tokens": take, "group": group})
                        remaining -= take
                        if not remaining:
                            break
                    if remaining:
                        raise ValueError(f"Insufficient {group} {split} tokens: missing {remaining}")
            splits[split] = {"tokens": sum(x["tokens"] for x in used), "sha256": sha256_file(target),
                             "sources": used}
        manifest = {"format_version": 1, "dtype": "<u2", "vocab_size": manifests[0]["vocab_size"],
                    "tokenizer_sha256": next(iter(hashes)),
                    "special_token_ids": {"<|pad|>": 0, "<|unk|>": 1, "<|bos|>": 2, "<|eos|>": 3},
                    "source_manifest_sha256": {str(p): sha256_file(p / "manifest.json") for p in roots},
                    "selection": "75% FineWeb-Edu, 25% Cosmopedia by tokens; concatenated then shuffled by training",
                    "splits": splits}
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        os.rename(stage, output)
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fineweb", action="append", required=True, type=Path)
    p.add_argument("--cosmopedia", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    print(json.dumps(assemble(a.fineweb, a.cosmopedia, a.output), indent=2))


if __name__ == "__main__":
    main()
