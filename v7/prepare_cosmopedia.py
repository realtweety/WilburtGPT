"""Stream and tokenize a pinned Cosmopedia sample with document-level holdout."""
import argparse
from collections import Counter
import hashlib
import itertools
import json
import os
from pathlib import Path
import tempfile

import numpy as np
from tokenizers import Tokenizer
from v6.prepare_corpus import normalize_text
from v6.tokenizer_experiment import SPECIAL_TOKENS, sha256_file

DATASET = "HuggingFaceTB/smollm-corpus"
CONFIG = "cosmopedia-v2"
REVISION = "3ba9d605774198c5868892d7a8deda78031a781f"


def prepare(records, tokenizer_path, output, target=750_000_000):
    output = Path(output).absolute()
    if output.exists() or target < 1:
        raise ValueError("Use a new output directory and a positive token target")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    if tokenizer.get_vocab_size() > 65536:
        raise ValueError("Expected uint16 vocabulary")
    bos, eos = (tokenizer.token_to_id(t) for t in ("<|bos|>", "<|eos|>"))
    if bos is None or eos is None:
        raise ValueError("Missing BOS/EOS")
    output.parent.mkdir(parents=True, exist_ok=True)
    seen, formats, counts, docs = set(), Counter(), Counter(), Counter()
    skipped = 0
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".cosmo-") as tmp:
        stage = Path(tmp) / "tokens"
        stage.mkdir()
        files = {s: (stage / (s + ".bin")).open("wb") for s in ("train", "validation")}
        try:
            while counts["train"] < target:
                batch = list(itertools.islice(records, 256))
                if not batch:
                    raise ValueError("Dataset exhausted before token target")
                accepted = []
                for row in batch:
                    fmt = row.get("format", "")
                    text = normalize_text(row.get("text") or "")
                    key = hashlib.sha256(text.encode()).digest()
                    if (not fmt.startswith(("textbook", "story", "dialogue")) or not text
                            or key in seen or any(t in text for t in SPECIAL_TOKENS)):
                        skipped += 1
                        continue
                    seen.add(key)
                    split = "validation" if int.from_bytes(key[:8], "big") % 20 == 0 else "train"
                    accepted.append((text, split, fmt))
                encodings = tokenizer.encode_batch([r[0] for r in accepted], add_special_tokens=False)
                for (_, split, fmt), encoding in zip(accepted, encodings):
                    ids = [bos, *encoding.ids, eos]
                    np.asarray(ids, dtype="<u2").tofile(files[split])
                    counts[split] += len(ids)
                    docs[split] += 1
                    formats[fmt] += 1
                if docs["train"] // 100000 != (docs["train"] - len(accepted)) // 100000:
                    print(f"Cosmopedia train tokens {counts['train']:,}", flush=True)
        finally:
            for f in files.values():
                f.close()
        if not counts["validation"]:
            raise ValueError("Empty validation split")
        manifest = {"format_version": 1, "dtype": "<u2", "vocab_size": tokenizer.get_vocab_size(),
                    "tokenizer_sha256": sha256_file(tokenizer_path),
                    "dataset": DATASET, "config": CONFIG, "revision": REVISION,
                    "license_as_declared": "ODC-BY-1.0",
                    "selection": "shuffled stream seed 42 buffer 10000; textbook/story/dialogue formats; exact normalized dedup",
                    "split": "SHA256 normalized text, first 8 bytes modulo 20 == 0 for validation",
                    "skipped": skipped, "formats": dict(formats),
                    "splits": {s: {"tokens": counts[s], "documents": docs[s],
                                   "sha256": sha256_file(stage / (s + ".bin"))}
                               for s in ("train", "validation")}}
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        os.rename(stage, output)
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tokenizer", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--target", type=int, default=750_000_000)
    a = p.parse_args()
    from datasets import load_dataset
    records = load_dataset(DATASET, CONFIG, split="train", streaming=True, revision=REVISION)
    records = iter(records.shuffle(seed=42, buffer_size=10000))
    print(json.dumps(prepare(records, a.tokenizer, a.output, a.target), indent=2), flush=True)


if __name__ == "__main__":
    main()
