"""
WilburtGPT v5 -- Dataset Download & Tokenization
Downloads FineWeb-Edu + Wikipedia + BookCorpus
Tokenizes everything and saves as memory-mapped numpy array

Run this ONCE on RunPod before training:
    python download_datasets_v5.py

Estimated download size: ~50-100GB
Estimated time: 30-60 minutes depending on connection
"""

import os
import numpy as np
import tiktoken
from pathlib import Path

_dir        = os.path.dirname(os.path.abspath(__file__))
tokens_path = os.path.join(_dir, 'wilburtgpt_v5_tokens.npy')
tmp_path    = tokens_path + '.tmp.bin'

# ---------------------------------------------------------------------------
# Config -- adjust these to control dataset size
# ---------------------------------------------------------------------------
FINEWEB_SAMPLES = 500_000
WIKIPEDIA_ROWS  = 500_000
BOOKCORPUS_ROWS = 2_000_000

# ---------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------
print("Loading tokenizer...")
enc       = tiktoken.get_encoding('gpt2')
EOT_TOKEN = enc.encode('<|endoftext|>', allowed_special={'<|endoftext|>'})[0]

def encode_text(text):
    return enc.encode(text, allowed_special={'<|endoftext|>'})

# ---------------------------------------------------------------------------
# Check if cache already exists
# ---------------------------------------------------------------------------
if os.path.exists(tokens_path):
    data = np.load(tokens_path, mmap_mode='r')
    print(f"Token cache already exists! {len(data):,} tokens")
    print("Delete wilburtgpt_v5_tokens.npy to re-tokenize.")
    exit(0)

# ---------------------------------------------------------------------------
# Install datasets library if needed
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Install datasets library if needed
# ---------------------------------------------------------------------------
try:
    from datasets import load_dataset

except ImportError:
    print("Installing datasets library...")
    os.system("pip install datasets -q")
    from datasets import load_dataset

# ---------------------------------------------------------------------------
# Write tokens directly to binary file -- zero RAM accumulation
# ---------------------------------------------------------------------------
print(f"\nStarting dataset download and tokenization...")
print(f"Writing tokens directly to disk at {tmp_path}")
print(f"This avoids loading everything into RAM at once.\n")

token_file    = open(tmp_path, 'wb')
total_written = 0
total_docs    = 0

def write_tokens(tokens):
    global total_written
    arr = np.array(tokens, dtype=np.uint16)
    arr.tofile(token_file)
    total_written += len(arr)

def flush_progress(dataset_name, docs, total):
    print(f"  {dataset_name}: {docs:,} docs | {total_written/1e9:.2f}B tokens written...")

# ---------------------------------------------------------------------------
# 1. FineWeb-Edu -- highest quality filtered educational web text
# ---------------------------------------------------------------------------
print("=" * 60)
print("Downloading FineWeb-Edu (HuggingFace)...")
print("This is the highest quality pretraining dataset available.")
print("=" * 60)

try:
    fineweb = load_dataset(
        "HuggingFaceFW/fineweb-edu",
        name="sample-10BT",  # 10 billion token sample -- perfect for 2B model
        split="train",
        streaming=True,
        trust_remote_code=True
    )

    fw_docs    = 0
    fw_skipped = 0
    chunk_toks = []
    CHUNK_SIZE = 25_000  # flush every 25k tokens

    for example in fineweb:
        if fw_docs >= FINEWEB_SAMPLES:
            break

        text = example.get('text', '').strip()
        if not text or len(text) < 100:
            fw_skipped += 1
            continue

        tokens = encode_text(text) + [EOT_TOKEN]
        chunk_toks.extend(tokens)
        fw_docs += 1

        if len(chunk_toks) >= CHUNK_SIZE:
            write_tokens(chunk_toks)
            chunk_toks = []

        if fw_docs % 100_000 == 0:
            flush_progress("FineWeb-Edu", fw_docs, total_written)

    if chunk_toks:
        write_tokens(chunk_toks)

    print(f"FineWeb-Edu done: {fw_docs:,} docs | {fw_skipped:,} skipped")
    total_docs += fw_docs

except Exception as e:
    print(f"FineWeb-Edu failed: {e}")
    print("Continuing with other datasets...")

# ---------------------------------------------------------------------------
# 2. Wikipedia -- encyclopedic factual knowledge
# ---------------------------------------------------------------------------
print("\n" + "=" * 60)
print("Downloading Wikipedia (English)...")
print("=" * 60)

try:
    wikipedia = load_dataset(
        "wikimedia/wikipedia",
        "20231101.en",
        split="train",
        streaming=True,
        trust_remote_code=True
    )

    wiki_docs  = 0
    chunk_toks = []

    for example in wikipedia:
        if wiki_docs >= WIKIPEDIA_ROWS:
            break

        text = example.get('text', '').strip()
        if not text:
            continue

        tokens = encode_text(text) + [EOT_TOKEN]
        chunk_toks.extend(tokens)
        wiki_docs += 1

        if len(chunk_toks) >= CHUNK_SIZE:
            write_tokens(chunk_toks)
            chunk_toks = []

        if wiki_docs % 500_000 == 0:
            flush_progress("Wikipedia", wiki_docs, total_written)

    if chunk_toks:
        write_tokens(chunk_toks)

    print(f"Wikipedia done: {wiki_docs:,} articles")
    total_docs += wiki_docs

except Exception as e:
    print(f"Wikipedia failed: {e}")
    print("Continuing with other datasets...")

# ---------------------------------------------------------------------------
# 3. BookCorpus -- long-form coherent text, great for language modeling
# ---------------------------------------------------------------------------
print("\n" + "=" * 60)
print("Downloading BookCorpus...")
print("=" * 60)

try:
    bookcorpus = load_dataset(
        "bookcorpus",
        split="train",
        streaming=True,
        trust_remote_code=True
    )

    book_docs  = 0
    chunk_toks = []

    for example in bookcorpus:
        if book_docs >= BOOKCORPUS_ROWS:
            break

        text = example.get('text', '').strip()
        if not text:
            continue

        tokens = encode_text(text) + [EOT_TOKEN]
        chunk_toks.extend(tokens)
        book_docs += 1

        if len(chunk_toks) >= CHUNK_SIZE:
            write_tokens(chunk_toks)
            chunk_toks = []

        if book_docs % 5_000_000 == 0:
            flush_progress("BookCorpus", book_docs, total_written)

    if chunk_toks:
        write_tokens(chunk_toks)

    print(f"BookCorpus done: {book_docs:,} sentences")
    total_docs += book_docs

except Exception as e:
    print(f"BookCorpus failed: {e}")
    print("Continuing...")

# ---------------------------------------------------------------------------
# Finalize -- convert binary to numpy
# ---------------------------------------------------------------------------
token_file.close()

print(f"\n{'='*60}")
print(f"All datasets done!")
print(f"Total documents: {total_docs:,}")
print(f"Total tokens:    {total_written:,} ({total_written/1e9:.2f}B)")
print(f"Converting to numpy format...")

# Use memmap to avoid loading into RAM
tokens_arr = np.memmap(tmp_path, dtype=np.uint16, mode='r')
np.save(tokens_path, tokens_arr)
del tokens_arr

os.remove(tmp_path)
print(f"Saved to {tokens_path}")
print(f"File size: {os.path.getsize(tokens_path)/1e9:.1f}GB")
print(f"\nReady to train! Run: python wilburtgpt_v5.py")
