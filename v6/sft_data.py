"""Prepare response-masked conversations from a pinned UltraChat slice."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

from .tokenizer_experiment import SPECIAL_TOKENS, sha256_file

DATASET = "HuggingFaceH4/ultrachat_200k"
REVISION = "8049631c405ae6576f93f445c6b8166f76f5505a"


def encode_conversation(messages, tokenizer, max_tokens):
    bos = tokenizer.token_to_id("<|bos|>")
    eos = tokenizer.token_to_id("<|eos|>")
    if bos is None or eos is None:
        raise ValueError("Tokenizer lacks BOS/EOS")
    ids, labels = [bos], [-100]
    expected = "user"
    for message in messages:
        role, content = message.get("role"), message.get("content")
        if role != expected or not isinstance(content, str) or not content.strip():
            return None
        if any(token in content for token in SPECIAL_TOKENS):
            return None
        header = "### User:\n" if role == "user" else "### Assistant:\n"
        prefix = tokenizer.encode(header, add_special_tokens=False).ids
        body = tokenizer.encode(content.strip(), add_special_tokens=False).ids
        ids.extend(prefix + body + [eos])
        labels.extend([-100] * len(prefix))
        labels.extend((body + [eos]) if role == "assistant" else [-100] * (len(body) + 1))
        expected = "assistant" if role == "user" else "user"
        if len(ids) >= max_tokens:
            break
    ids, labels = ids[:max_tokens], labels[:max_tokens]
    if len(ids) < 2 or not any(label != -100 for label in labels[1:]):
        return None
    return {"ids": ids, "labels": labels}


def prepare(records, tokenizer_path, output, limit, max_tokens, sample_modulus=1):
    from tokenizers import Tokenizer
    import itertools
    tokenizer_path, output = Path(tokenizer_path), Path(output).absolute()
    if output.exists():
        raise FileExistsError(output)
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    output.parent.mkdir(parents=True, exist_ok=True)
    counts = {s: {"examples": 0, "tokens": 0, "supervised_tokens": 0} for s in ("train", "validation")}
    skipped = 0
    seen = set()
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".sft-") as temp:
        stage = Path(temp) / "data"
        stage.mkdir()
        files = {s: (stage / f"{s}.jsonl").open("w", encoding="utf-8") for s in counts}
        try:
            for record in itertools.islice(records, limit):
                key = record.get("prompt_id")
                if not key or key in seen:
                    skipped += 1
                    continue
                seen.add(key)
                encoded = encode_conversation(record["messages"], tokenizer, max_tokens)
                if encoded is None:
                    skipped += 1
                    continue
                bucket = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) % 100
                split = "validation" if bucket < 5 else "train"
                encoded["id"] = key
                files[split].write(json.dumps(encoded, separators=(",", ":")) + "\n")
                counts[split]["examples"] += 1
                counts[split]["tokens"] += len(encoded["ids"])
                counts[split]["supervised_tokens"] += sum(x != -100 for x in encoded["labels"])
        finally:
            for f in files.values():
                f.close()
        if not all(c["examples"] for c in counts.values()):
            raise ValueError("Empty SFT split")
        for split in counts:
            counts[split]["sha256"] = sha256_file(stage / f"{split}.jsonl")
        manifest = {"format_version": 1, "dataset": DATASET, "revision": REVISION,
                    "source_split": "train_sft",
                    "selection": ("first records in stream order" if sample_modulus == 1 else
                                  f"prompt ID hash bucket 0 of {sample_modulus}, in stream order"),
                    "limit": limit, "max_tokens": max_tokens,
                    "tokenizer_sha256": sha256_file(tokenizer_path),
                    "format": "BOS + repeated role headers, content, EOS; assistant content and EOS supervised",
                    "skipped": skipped, "splits": counts}
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        os.rename(stage, output)
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--limit", type=int, default=10000)
    p.add_argument("--max-tokens", type=int, default=1025)
    p.add_argument("--sample-modulus", type=int, default=1)
    args = p.parse_args()
    if args.limit < 100 or args.max_tokens < 8 or args.sample_modulus < 1:
        p.error("Use at least 100 records and 8 tokens")
    from datasets import load_dataset
    records = load_dataset(DATASET, split="train_sft", streaming=True, revision=REVISION)
    if args.sample_modulus != 1:
        records = (r for r in records if r.get("prompt_id") and
                   int(hashlib.sha256(r["prompt_id"].encode()).hexdigest()[8:16], 16)
                   % args.sample_modulus == 0)
    print(json.dumps(prepare(records, args.tokenizer, args.output, args.limit, args.max_tokens,
                             args.sample_modulus), indent=2), flush=True)


if __name__ == "__main__":
    main()
