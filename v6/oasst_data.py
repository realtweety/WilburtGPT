"""Prepare ranked, English, human-written OpenAssistant conversation paths."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import tempfile

from .sft_data import encode_conversation
from .tokenizer_experiment import sha256_file

DATASET = "OpenAssistant/oasst1"
REVISION = "fdf72ae0827c1cda404aff25b6603abec9e3399b"


def acceptable(row):
    if (row.get("lang") != "en" or row.get("deleted") or row.get("synthetic")
            or row.get("review_result") is False or not (row.get("text") or "").strip()):
        return False
    labels = row.get("labels") or {}
    for key in ("sexual_content", "hate_speech", "violence", "toxicity", "spam"):
        value = labels.get(key) if isinstance(labels, dict) else None
        if isinstance(value, dict) and value.get("count", 0) and value.get("value", 0) > 0.3:
            return False
    return True


def paths(rows):
    by_id = {r["message_id"]: r for r in rows}
    children = defaultdict(list)
    roots = []
    for row in by_id.values():
        if not acceptable(row):
            continue
        if row["role"] == "prompter" and not row.get("parent_id"):
            roots.append(row)
        elif row.get("parent_id") in by_id:
            children[row["parent_id"]].append(row)
    def priority(row):
        rank = row.get("rank")
        labels = row.get("labels") or {}
        quality = labels.get("quality") if isinstance(labels, dict) else None
        score = quality.get("value", 0) if isinstance(quality, dict) else 0
        return (rank is None, rank if rank is not None else 999, -score, row["message_id"])
    for root in sorted(roots, key=lambda r: r["message_id"]):
        current, messages, visited = root, [], set()
        expected = "prompter"
        while current["message_id"] not in visited and len(messages) < 12:
            visited.add(current["message_id"])
            if current["role"] != expected:
                break
            messages.append({"role": "user" if expected == "prompter" else "assistant",
                             "content": current["text"]})
            expected = "assistant" if expected == "prompter" else "prompter"
            options = [r for r in children[current["message_id"]] if r["role"] == expected]
            if not options:
                break
            current = min(options, key=priority)
        if len(messages) >= 2:
            if messages[-1]["role"] == "user":
                messages.pop()
            yield root["message_id"], messages


def prepare(splits, tokenizer_path, output, max_tokens=1025):
    from tokenizers import Tokenizer
    output = Path(output).absolute()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    counts = {}
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".oasst-") as temp:
        stage = Path(temp) / "data"
        stage.mkdir()
        tree_ids = {}
        for split in ("train", "validation"):
            count = tokens = supervised = skipped = 0
            tree_ids[split] = set()
            path = stage / f"{split}.jsonl"
            with path.open("w", encoding="utf-8") as out:
                for key, messages in paths(splits[split]):
                    encoded = encode_conversation(messages, tokenizer, max_tokens)
                    if encoded is None:
                        skipped += 1
                        continue
                    tree_ids[split].add(key)
                    encoded["id"] = key
                    out.write(json.dumps(encoded, separators=(",", ":")) + "\n")
                    count += 1
                    tokens += len(encoded["ids"])
                    supervised += sum(x != -100 for x in encoded["labels"])
            counts[split] = {"examples": count, "tokens": tokens, "supervised_tokens": supervised,
                             "skipped": skipped, "sha256": sha256_file(path)}
        if tree_ids["train"] & tree_ids["validation"]:
            raise ValueError("Conversation roots overlap between splits")
        if not all(c["examples"] for c in counts.values()):
            raise ValueError("Empty split")
        manifest = {"format_version": 1, "dataset": DATASET, "revision": REVISION,
                    "license_as_declared": "Apache-2.0", "max_tokens": max_tokens,
                    "tokenizer_sha256": sha256_file(tokenizer_path),
                    "selection": "one ranked human English path per root, original dataset splits",
                    "splits": counts}
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        os.rename(stage, output)
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    from datasets import load_dataset
    splits = load_dataset(DATASET, revision=REVISION)
    print(json.dumps(prepare(splits, args.tokenizer, args.output), indent=2))


if __name__ == "__main__":
    main()
