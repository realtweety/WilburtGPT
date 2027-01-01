"""Train byte-level BPE tokenizers and compare them on held-out validation text."""
import argparse
from collections import Counter
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import tempfile
import time

SPECIAL_TOKENS = ["<|pad|>", "<|unk|>", "<|bos|>", "<|eos|>"]


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def text_batches(path, batch_size=64):
    batch = []
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            batch.append(json.loads(line)["text"])
            if len(batch) == batch_size:
                yield batch
                batch = []
    if batch:
        yield batch


def train_tokenizer(train_path, vocab_size):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    if vocab_size < 256 + len(SPECIAL_TOKENS):
        raise ValueError("Vocabulary must fit the byte alphabet and special tokens")
    tokenizer = Tokenizer(models.BPE(unk_token=SPECIAL_TOKENS[1]))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        special_tokens=SPECIAL_TOKENS,
        show_progress=False,
    )
    tokenizer.train_from_iterator(text_batches(train_path), trainer=trainer)
    return tokenizer


def evaluate(tokenizer, validation_path):
    usage = Counter()
    documents = characters = byte_count = mismatches = 0
    encode_seconds = 0.0
    for batch in text_batches(validation_path):
        start = time.perf_counter()
        encodings = tokenizer.encode_batch(batch, add_special_tokens=False)
        encode_seconds += time.perf_counter() - start
        for text, encoding in zip(batch, encodings):
            documents += 1
            characters += len(text)
            byte_count += len(text.encode("utf-8"))
            usage.update(encoding.ids)
            decoded = tokenizer.decode(encoding.ids, skip_special_tokens=False)
            mismatches += decoded != text
    if not documents or not characters:
        raise ValueError("Validation split must contain nonempty text")
    tokens = sum(usage.values())
    return {
        "documents": documents,
        "characters": characters,
        "utf8_bytes": byte_count,
        "tokens": tokens,
        "tokens_per_character": tokens / characters,
        "bytes_per_token": byte_count / tokens,
        "distinct_token_ids": len(usage),
        "vocab_fraction_used": len(usage) / tokenizer.get_vocab_size(),
        "unknown_tokens": usage[tokenizer.token_to_id(SPECIAL_TOKENS[1])],
        "roundtrip_mismatches": mismatches,
        "encode_seconds": encode_seconds,
        "characters_per_second": characters / encode_seconds if encode_seconds else None,
    }


def run_experiment(corpus_dir, output_dir, sizes):
    corpus_dir, output_dir = Path(corpus_dir), Path(output_dir).absolute()
    if output_dir.exists():
        raise FileExistsError(f"Output already exists: {output_dir}")
    if len(set(sizes)) != len(sizes) or not sizes:
        raise ValueError("Vocabulary sizes must be nonempty and unique")
    manifest = json.loads((corpus_dir / "manifest.json").read_text(encoding="utf-8"))
    for split in ("train", "validation"):
        if sha256_file(corpus_dir / f"{split}.jsonl") != manifest["splits"][split]["sha256"]:
            raise ValueError(f"{split} split does not match its manifest")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "tokenizers_version": importlib.metadata.version("tokenizers"),
        "rayon_num_threads": os.environ.get("RAYON_NUM_THREADS", "default"),
        "train_sha256": manifest["splits"]["train"]["sha256"],
        "validation_sha256": manifest["splits"]["validation"]["sha256"],
        "special_tokens": SPECIAL_TOKENS,
        "min_frequency": 2,
        "results": [],
    }
    with tempfile.TemporaryDirectory(dir=output_dir.parent, prefix=".tokenizers-") as temp:
        staging = Path(temp) / "experiment"
        staging.mkdir()
        for size in sizes:
            print(f"Training vocabulary {size:,}...", flush=True)
            start = time.perf_counter()
            tokenizer = train_tokenizer(corpus_dir / "train.jsonl", size)
            training_seconds = time.perf_counter() - start
            path = staging / f"bpe_{size}.json"
            tokenizer.save(str(path))
            metrics = evaluate(tokenizer, corpus_dir / "validation.jsonl")
            report["results"].append({
                "requested_vocab_size": size,
                "actual_vocab_size": tokenizer.get_vocab_size(),
                "tokenizer_sha256": sha256_file(path),
                "special_token_ids": {token: tokenizer.token_to_id(token) for token in SPECIAL_TOKENS},
                "training_seconds": training_seconds,
                **metrics,
            })
        (staging / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        os.rename(staging, output_dir)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sizes", type=int, nargs="+", default=[8192, 16384, 32768])
    args = parser.parse_args()
    try:
        report = run_experiment(args.corpus, args.output, args.sizes)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Error: {error}\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
