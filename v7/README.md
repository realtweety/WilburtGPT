# WilburtGPT v7

The v7 experiment trains a 152,069,120-parameter decoder from scratch on
General English. It reuses the v6 model implementation and tokenizer.
The original v6 checkpoints remain untouched.

## Model and training

The model has 12 layers, width 1024, 16 query heads, 4 KV heads, SwiGLU
width 2816, RMSNorm, RoPE, a 16,384-token vocabulary and a 1024-token context.
The configuration is in [model.json](configs/model.json).

Training uses BF16, AdamW, batch size 8, a 3,000-step warmup, cosine decay,
gradient clipping, fused AdamW and default PyTorch compilation. The full run
has 366,210 updates and processes 2,999,992,320 next-token targets.
The remaining few thousand packed tokens are outside the update budget.
See [train.json](configs/train.json) for exact settings.

## Corpus

The training stream contains 2.25B FineWeb-Edu tokens and 750M Cosmopedia
tokens, with one extra next-token target boundary token. Validation contains
10M tokens in the same 75/25 ratio. Training shuffles nonoverlapping windows
across the combined stream. Validation windows are sampled with a fixed seed.

- [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu)
  `sample-10BT`, revision `fc9850dff5e2d0f8f776efe41b24a1c49556cfc5`.
  The stream uses the v6 full and continuation training splits and a new
  nonoverlapping slice. Exact normalized duplicates are excluded when
  importing the new slice.
- [Cosmopedia v2](https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus)
  revision `3ba9d605774198c5868892d7a8deda78031a781f`.
  Textbook, story and dialogue formats are selected from a seeded shuffled
  stream. Exact normalized duplicates are removed within this source.
  Document hashes determine the train/validation split.

Both dataset cards declare ODC-BY. Web content and generated text may have
additional provenance considerations. Exact deduplication does not remove
near duplicates. The validation mixture is a development set for monitoring.
The source data, packed streams and checkpoints remain local.

## Run

The commands use the existing `v6/.venv-gpu` environment. First prepare the
v6 full and continuation token streams as described in [v6](../v6/README.md).
Then run from the repository root, using new output paths.

```bash
PY=v6/.venv-gpu/bin/python
$PY -m v7.prepare_fineweb \
  --prior v6/data/fineweb_full_splits --prior v6/data/fineweb_fresh_splits \
  --output v7/data/fineweb_extra.jsonl --documents 200000
$PY -m v6.prepare_corpus --input v7/data/fineweb_extra.jsonl \
  --output v7/data/fineweb_extra_splits \
  --source 'FineWeb-Edu sample-10BT pinned v7 continuation slice'
$PY -m v6.pack_tokens --corpus v7/data/fineweb_extra_splits \
  --tokenizer v6/data/tokenizer_pilot/bpe_16384.json \
  --output v7/data/fineweb_extra_tokens
$PY -m v7.prepare_cosmopedia \
  --tokenizer v6/data/tokenizer_pilot/bpe_16384.json \
  --output v7/data/cosmopedia_tokens
$PY -m v7.assemble --fineweb v6/data/fineweb_full_tokens \
  --fineweb v6/data/fineweb_fresh_tokens --fineweb v7/data/fineweb_extra_tokens \
  --cosmopedia v7/data/cosmopedia_tokens --output v7/data/general_3b
$PY -m v7.launch
```

The launcher detaches the process and writes its PID to
`v7/runs/full_3b.pid.json`. Follow progress with

```bash
tail -f v7/runs/full_3b.log
```

The latest checkpoint is saved atomically to
`v7/runs/full_3b/last.pt` every 2,000 updates and at completion. If the
process stops unexpectedly, check the log and PID, then run
`v6/.venv-gpu/bin/python -m v7.launch --resume`. Resume uses the same
configuration and verifies the data fingerprint.

## Initial checks

The 200-step smoke test used the same model and batch shape on a local
FineWeb-Edu stream. It reached approximately 67,700 tokens/s in its second
interval with 6,620 MiB peak PyTorch allocation. Actual sustained throughput
can differ. A 3B-token run at 67,700 tokens/s would take about 12.3 hours,
plus startup and any interruptions.

Run the pipeline test with

```bash
v6/.venv-gpu/bin/python -m unittest discover -s v7/tests -v
```

After pretraining, compare the base model with v6 on fixed held-out windows
and generated continuations. Instruction tuning and chat evaluation remain
separate stages.
