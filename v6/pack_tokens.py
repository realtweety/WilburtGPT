"""Pack training and validation documents into contiguous token streams."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np
from tokenizers import Tokenizer

from .tokenizer_experiment import SPECIAL_TOKENS, sha256_file, text_batches


def pack(corpus_dir, tokenizer_path, output_dir):
    corpus_dir, tokenizer_path = Path(corpus_dir), Path(tokenizer_path)
    output_dir = Path(output_dir).absolute()
    if output_dir.exists():
        raise FileExistsError(f"Output already exists: {output_dir}")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    vocab_size = tokenizer.get_vocab_size()
    special_ids = {token: tokenizer.token_to_id(token) for token in SPECIAL_TOKENS}
    if any(value is None for value in special_ids.values()):
        raise ValueError("Tokenizer is missing required special tokens")
    dtype = np.dtype("<u2" if vocab_size <= 65536 else "<u4")
    corpus_manifest = json.loads((corpus_dir / "manifest.json").read_text(encoding="utf-8"))
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "format_version": 1,
        "dtype": dtype.str,
        "vocab_size": vocab_size,
        "tokenizer_sha256": sha256_file(tokenizer_path),
        "special_token_ids": special_ids,
        "splits": {},
    }
    with tempfile.TemporaryDirectory(dir=output_dir.parent, prefix=".pack-") as temp:
        staging = Path(temp) / "tokens"
        staging.mkdir()
        for split in ("train", "validation"):
            source = corpus_dir / f"{split}.jsonl"
            source_hash = sha256_file(source)
            if source_hash != corpus_manifest["splits"][split]["sha256"]:
                raise ValueError(f"{split} split does not match its manifest")
            documents = tokens = 0
            target = staging / f"{split}.bin"
            with target.open("wb") as stream:
                for batch in text_batches(source):
                    if any(token in text for text in batch for token in SPECIAL_TOKENS):
                        raise ValueError("Document contains a reserved special token")
                    for encoding in tokenizer.encode_batch(batch, add_special_tokens=False):
                        ids = [special_ids["<|bos|>"], *encoding.ids, special_ids["<|eos|>"]]
                        if min(ids) < 0 or max(ids) >= vocab_size:
                            raise ValueError("Token ID outside vocabulary")
                        np.asarray(ids, dtype=dtype).tofile(stream)
                        documents += 1
                        tokens += len(ids)
            if tokens < 2:
                raise ValueError(f"{split} is empty")
            manifest["splits"][split] = {
                "documents": documents, "tokens": tokens,
                "source_sha256": source_hash, "sha256": sha256_file(target),
            }
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        os.rename(staging, output_dir)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        print(json.dumps(pack(args.corpus, args.tokenizer, args.output), indent=2))
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
