# WilburtGPT v6

## Research goal

Train a small General English language model from scratch on local hardware, then supervised fine-tune it for instruction following.

## Proposed baseline

- Decoder-only Transformer with RoPE, RMSNorm, SwiGLU and grouped-query attention
- Approximately 88M parameters with a tied 16K vocabulary embedding
- 12 layers, width 768, 12 attention heads, 4 KV heads, FFN width 2048
- Context length 1024, AdamW and BF16 where supported
- Primary device is the RTX 4070 Ti SUPER 16GB

## First experiments

1. Prepare a small, documented English corpus with document-level train and validation splits.
2. Train byte-level BPE tokenizers with 8K, 16K and 32K vocabularies on the same training sample.
3. Compare compression, vocabulary usage and encoding speed on held-out text.
4. Implement and test the model before starting a short training run.

This is a proposed design. Implementation and experiments are pending.

## Corpus preparation

The first implemented stage accepts local UTF-8 JSONL with one object per
document and a string `text` field. It normalizes Unicode and line endings,
removes empty documents and exact normalized duplicates, and assigns whole
documents to approximately 90/5/5 train/validation/test splits using a seeded
hash. Assignments are stable for the same text and seed. Output order follows
the input. Near-duplicate detection is not implemented.

Run the included tiny synthetic smoke test from the repository root:

```bash
python3 v6/prepare_corpus.py \
  --input v6/examples/pilot.jsonl \
  --output v6/data/pilot \
  --source "Original synthetic smoke-test fixture" \
  --seed 42
python3 -m unittest discover -s v6/tests -v
```

Use a new output directory for each run. The output contains three JSONL files
and a manifest with the input hash, source label, split hashes, counts and
configuration. Small corpora can have empty splits. The fixture is for testing
the pipeline only and is far too small for training.

For real data, record the dataset version and license in the source description.
Keep data under `v6/data/` so it stays out of Git. Train tokenizers on the
training split only and use validation for comparisons. Reserve the test split
for final evaluation.
