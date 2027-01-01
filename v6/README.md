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

## Real English pilot

We selected [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/blob/v1.0.0/README.md),
an English educational web corpus. The dataset card declares ODC-BY 1.0.
Individual web pages may carry their own rights and sensitive content.
Retain attribution and review applicable terms before redistributing text.
Educational filtering can bias the corpus toward explanatory prose. We may
later add stories and conversational text.

The importer streams the first 2,000 records of `sample-10BT` at the pinned
revision in `import_fineweb.py`. This is a bounded pipeline pilot, not a random
representative sample. The raw JSONL retains available source IDs and URLs
locally. The adjacent manifest records the revision, selection and file hash.

From the repository root, on Linux with uv installed

```bash
uv venv --python 3.14 v6/.venv
uv pip sync --python v6/.venv/bin/python v6/requirements.lock.txt
v6/.venv/bin/python v6/import_fineweb.py --output v6/data/fineweb_pilot.jsonl --limit 2000
v6/.venv/bin/python v6/prepare_corpus.py \
  --input v6/data/fineweb_pilot.jsonl --output v6/data/fineweb_pilot_splits \
  --source "FineWeb-Edu sample-10BT, revision fc9850dff5e2d0f8f776efe41b24a1c49556cfc5, first 2000 records, ODC-BY-1.0" --seed 42
```

Streaming requires internet access. Use new output paths on repeated runs.
Files under `v6/data/` and the virtual environment stay local.

## Tokenizer pilot

Train byte-level BPE on the training split and compare compression on validation
only. The full tokenizer files and raw text remain under the ignored data
directory. The aggregate results are in
[`experiments/tokenizer_pilot_summary.json`](experiments/tokenizer_pilot_summary.json).

```bash
RAYON_NUM_THREADS=4 v6/.venv/bin/python v6/tokenizer_experiment.py \
  --corpus v6/data/fineweb_pilot_splits --output v6/data/tokenizer_pilot
v6/.venv/bin/python -m unittest discover -s v6/tests -v
```

Use a fresh output directory on repeat runs. Each experiment records the input
hashes, tokenizer hashes, special token IDs, compression and timing. Timing
varies with machine load. The pilot was repeated with identical tokenizer
file hashes on this machine. The test split is not used for selection.

| Vocabulary | Validation tokens | Bytes per token |
| --- | ---: | ---: |
| 8,192 | 194,375 | 3.90 |
| 16,384 | 176,935 | 4.29 |
| 32,768 | 165,637 | 4.58 |

All three had zero unknown tokens and zero round-trip mismatches on this
validation slice. Start with 16K as a working hypothesis. Revisit on a larger,
more diverse corpus before finalizing the vocabulary.

## Model baseline

[`model.py`](model.py) implements a configurable decoder-only Transformer.
The baseline in [`configs/baseline.json`](configs/baseline.json) has
**88,099,584 unique trainable parameters** with tied input and output weights.

| Component | Baseline |
| --- | --- |
| Layers / width | 12 / 768 |
| Query / KV heads | 12 / 4 |
| FFN | SwiGLU, width 2048 |
| Position / normalization | RoPE, pre-RMSNorm |
| Context / vocabulary | 1024 / 16384 |

The model returns logits and an optional cross-entropy loss. Supply targets
already shifted by one token. Use `-100` for positions excluded from loss.

```python
import torch
from v6.model import ModelConfig, WilburtGPT

model = WilburtGPT(ModelConfig.from_json("v6/configs/baseline.json"))
tokens = torch.randint(0, model.config.vocab_size, (1, 17))
logits, loss = model(tokens[:, :-1], tokens[:, 1:])
loss.backward()
```

For CPU development, add the pinned CPU wheel to the existing environment

```bash
uv pip install --python v6/.venv/bin/python \
  --index https://download.pytorch.org/whl/cpu -r v6/requirements-torch-cpu.txt
OMP_NUM_THREADS=4 RAYON_NUM_THREADS=4 v6/.venv/bin/python -m unittest discover -s v6/tests -v
```

The CPU wheel is for correctness tests. A CUDA-enabled PyTorch installation
and GPU memory/throughput checks are still needed before pretraining.
Generation with a KV cache and a training loop are not implemented yet.

## Single-GPU pretraining

The pipeline packs documents with BOS/EOS boundaries into little-endian
memory-mapped token streams. Training samples random contiguous windows,
uses AdamW with cosine decay and warmup, gradient accumulation and clipping,
and can run with BF16 autocast. Validation uses a separate fixed sampler.

The CUDA environment used for the smoke test is pinned in
`requirements-gpu.lock.txt` for Linux and Python 3.14. It requires a compatible
NVIDIA driver. Set it up separately from the CPU development environment

```bash
uv venv --python 3.14 v6/.venv-gpu
uv pip sync --python v6/.venv-gpu/bin/python \
  --extra-index-url https://download.pytorch.org/whl/cu132 v6/requirements-gpu.lock.txt
```

After preparing the corpus and tokenizer pilot above, pack the chosen tokenizer

```bash
v6/.venv-gpu/bin/python -m v6.pack_tokens \
  --corpus v6/data/fineweb_pilot_splits \
  --tokenizer v6/data/tokenizer_pilot/bpe_16384.json --output v6/data/pilot_tokens
```

Run a short smoke test on the first visible CUDA device, stopping at step 3

```bash
OMP_NUM_THREADS=4 v6/.venv-gpu/bin/python -m v6.train \
  --model-config v6/configs/baseline.json --train-config v6/configs/smoke_train.json \
  --data v6/data/pilot_tokens --run v6/runs/gpu_smoke --stop-after 3
```

Resume with the same configurations and data

```bash
OMP_NUM_THREADS=4 v6/.venv-gpu/bin/python -m v6.train \
  --model-config v6/configs/baseline.json --train-config v6/configs/smoke_train.json \
  --data v6/data/pilot_tokens --run v6/runs/gpu_smoke --resume
```

Checkpoints include optimizer, sampler and PyTorch RNG states. Resume checks
the configuration, data manifest and PyTorch version. Exact CPU resume is
tested. GPU results can vary across hardware and backend versions.

The [recorded smoke metrics](experiments/gpu_smoke_metrics.jsonl) came from
the RTX 4070 Ti SUPER with PyTorch 2.16.0+cu132. Six optimizer steps processed
6,144 tokens. Peak allocated CUDA memory was about 1,908 MiB. These short
runs include validation and checkpoint overhead and do not establish
steady-state throughput or model quality. Full-context memory use still
needs measurement. Checkpoints and run logs stay local under `v6/runs/`.

## Intermediate pretraining corpus

The local FineWeb-Edu 120,000-document slice has been prepared and packed
with the pilot 16K tokenizer. It contains 123,478,933 training tokens and
6,605,402 validation tokens. See
[`experiments/corpus_120k_summary.json`](experiments/corpus_120k_summary.json)
for provenance, counts and hashes.

The slice uses the first documents in streaming order and includes the
earlier pilot. It is suitable for the proposed 100M-token intermediate run.
The test split remains unpacked. Raw text and packed streams stay local.

During this import the Python process lingered after writing the raw output.
The output hash was verified against its manifest before preparation continued.

## 100M-token intermediate run

The proposed [intermediate configuration](configs/intermediate_train.json)
processes 100,007,936 tokens over 12,208 optimizer steps. Sampling is with
replacement, so this is a count of tokens processed, including repeats.
The run uses the local 120K-document packed corpus and the baseline model.

Start from the repository root with a new run directory

```bash
OMP_NUM_THREADS=4 v6/.venv-gpu/bin/python -m v6.train \
  --model-config v6/configs/baseline.json \
  --train-config v6/configs/intermediate_train.json \
  --data v6/data/fineweb_120k_tokens --run v6/runs/intermediate_100m
```

To resume, repeat the command with `--resume`. The most recent checkpoint
is saved as `last.pt` and overwritten at each save interval. Metrics are
written to `metrics.jsonl`.

### First intermediate run

The 100M-token run completed all 12,208 optimizer steps in approximately
25 minutes of wall time. Final sampled validation loss was 3.8001
(perplexity 44.7). The checkpoint was loaded and its model tensors verified
finite. Results are recorded in the
[run summary](experiments/intermediate_100m_summary.json) and
[metrics log](experiments/intermediate_100m_metrics.jsonl).
The checkpoint remains local under `v6/runs/intermediate_100m/`.
Validation uses fixed sampled windows, and training samples can repeat.

## Checkpoint evaluation

Evaluate the intermediate checkpoint on 100 fixed validation batches and
generate six seeded prompt continuations

```bash
OMP_NUM_THREADS=4 v6/.venv-gpu/bin/python -m v6.evaluate \
  --checkpoint v6/runs/intermediate_100m/last.pt \
  --data v6/data/fineweb_120k_tokens \
  --tokenizer v6/data/tokenizer_pilot/bpe_16384.json \
  --output v6/runs/intermediate_100m/evaluation.json
```

The [evaluation summary](experiments/intermediate_100m_evaluation.json)
records loss and perplexity over 204,800 sampled validation tokens.
The larger sample uses a different seed from training-time validation.
Generated samples stay local. The base model produces plausible fragments
but shows repetition and factual errors. This evaluation does not measure
instruction-following or performance on the reserved test split.

## Full-budget configuration

[`configs/full_train.json`](configs/full_train.json) proposes a fresh run
of 1,760,002,048 processed tokens. It is not yet launched. The full corpus
still needs preparation and verification. The current trainer samples with
replacement, so processed tokens do not imply an equal number of unique
tokens. Resume requires identical data and configuration. Continuing the
intermediate checkpoint on a larger corpus would require an explicit
warm-start path and a new learning-rate schedule.

### Full-run window sampling

The full configuration uses `sampling_mode: shuffled`. Training visits
non-overlapping input windows in a seeded random order each epoch, then
reshuffles. The short tail of the stream is omitted. Adjacent windows share
one boundary token for next-token targets. Checkpoints record the window
position and restore it across epochs. Validation still uses fixed random
windows. Older configurations default to random sampling with replacement.

For a single pass, prepare at least the planned number of training tokens
plus the final boundary token. Verify the corpus size and source mixture
before starting the full run.

## Full corpus preparation

The local full-budget corpus is ready at `v6/data/fineweb_full_tokens/`.
It contains 1,810,101,811 training tokens and 101,670,586 validation tokens,
using the existing 16K tokenizer. The test split is held out as JSONL and
has not been packed. See the [corpus summary](experiments/corpus_full_summary.json)
for source revision, counts and hashes.

This is the first 1.8M documents of the pinned FineWeb-Edu stream, with exact
normalized duplicates removed. It includes the earlier pilot and is not a
random sample or a mixture of sources. The packed hashes were verified
against the manifest. The importer lingered after writing its output;
its raw hash was verified before the process was stopped. Preparation took
approximately 18 minutes from raw file creation to the packed manifest.

The full training run has not been started.

## Optimized full-run default

`configs/full_train.json` now uses microbatch 8, accumulation 1, fused AdamW
and default `torch.compile`. The effective batch remains 8,192 tokens.
The original settings are preserved in `configs/full_train_baseline.json`.
See the [optimization report](experiments/gpu_optimization/REPORT.md)
for measurements and compatibility details.

The optimized continuation uses a separate run directory. Migrate an existing
shuffled checkpoint with `v6.experiments.gpu_optimization.migrate` before
resuming with the new configuration. The migration preserves optimizer state,
schedule and window position.

### Full pretraining completed

The full run reached step 214,844 and processed 1,760,002,048 tokens.
The optimized continuation finished in about 3 hours 43 minutes after
step 16,000. Final sampled validation loss was 3.1416, perplexity 23.14.
The checkpoint loaded with finite model tensors.

See the [summary](experiments/full_1p76b_summary.json) and
[optimized metrics](experiments/full_1p76b_optimized_metrics.jsonl).
The final checkpoint is local at `v6/runs/full_1p76b_optimized/last.pt`.

## Interactive base-model completion

From the repository root, run

```bash
v6/.venv-gpu/bin/python -m v6.complete \
  --checkpoint v6/runs/full_1p76b_optimized/last.pt \
  --tokenizer v6/data/tokenizer_pilot/bpe_16384.json \
  --manifest v6/data/fineweb_full_tokens/manifest.json
```

Enter a text prefix and press Enter. Type `/quit` to exit. Each prefix is
independent. This is a pretrained completion model and has not received
instruction tuning. Add `--prompt "Once upon a time"` for a single completion.
Use `--device cpu` if the GPU is occupied.

## Supervised fine-tuning pilot

The pilot uses the first 10,000 records of
[UltraChat 200k](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k)
`train_sft` at a pinned revision. The card declares MIT and describes the
conversations as synthetic. The dataset authors request citation of
[Ding et al.](https://arxiv.org/abs/2305.14233). Prompt IDs determine a
separate validation split. The official test split remains unused.

The prepared data has 9,182 training and 496 validation conversations.
Role headers and user text are masked. Assistant content and EOS receive
loss. Training uses full-parameter BF16 fine-tuning for one epoch.
The base checkpoint is preserved.

```bash
v6/.venv-gpu/bin/python -m v6.sft_data \
  --tokenizer v6/data/tokenizer_pilot/bpe_16384.json \
  --output v6/data/sft_ultrachat_10k --limit 10000
OMP_NUM_THREADS=4 v6/.venv-gpu/bin/python -m v6.sft_train \
  --base v6/runs/full_1p76b_optimized/last.pt \
  --data v6/data/sft_ultrachat_10k --run v6/runs/sft_ultrachat_pilot \
  --config v6/configs/sft_pilot.json
```

Use a new output path for a new run. Add `--resume` to continue an
existing checkpoint with the same configuration and data.

Compare response-only validation loss and fixed prompts

```bash
OMP_NUM_THREADS=4 v6/.venv-gpu/bin/python -m v6.sft_evaluate \
  --base v6/runs/full_1p76b_optimized/last.pt \
  --sft v6/runs/sft_ultrachat_pilot/last.pt \
  --data v6/data/sft_ultrachat_10k \
  --tokenizer v6/data/tokenizer_pilot/bpe_16384.json \
  --output v6/runs/sft_ultrachat_pilot/evaluation.json
```

The [pilot summary](experiments/sft_ultrachat_pilot_summary.json) records
a response loss improvement from 2.456 to 1.879 on 128 held-out examples.
Generated answers still show factual errors, repetition and missed
instructions. The pilot does not establish reliable chat quality.

Try the fine-tuned model locally

```bash
v6/.venv-gpu/bin/python -m v6.chat \
  --checkpoint v6/runs/sft_ultrachat_pilot/last.pt \
  --tokenizer v6/data/tokenizer_pilot/bpe_16384.json
```

Use `/reset` to clear the conversation and `/quit` to exit.

## Instruction-data experiments

The [comparison summary](experiments/sft_coherence_summary.json) covers the
original base, UltraChat pilot, OpenAssistant, short-answer filtering and a
larger mixed run. The mixed run improved response loss on the same held-out
examples, but still produced factual errors and repetitive text. The five
keyword checks are exploratory and can match incorrect answers.

[OpenAssistant OASST1](https://huggingface.co/datasets/OpenAssistant/oasst1)
declares Apache-2.0. The preparation selects one ranked English human-written
path per tree and keeps the original splits. See the
[dataset paper](https://arxiv.org/abs/2304.07327). The mixed run combines
3,476 OpenAssistant training conversations with 46,039 UltraChat conversations
selected by a deterministic prompt-ID hash. Training shuffles the combined
examples and masks all non-assistant tokens. Each new run starts from the
original pretrained checkpoint.

```bash
v6/.venv-gpu/bin/python -m v6.oasst_data \
  --tokenizer v6/data/tokenizer_pilot/bpe_16384.json \
  --output v6/data/sft_oasst_english
v6/.venv-gpu/bin/python -m v6.sft_data \
  --tokenizer v6/data/tokenizer_pilot/bpe_16384.json \
  --output v6/data/sft_ultrachat_spread_50k --limit 50000 --sample-modulus 4
v6/.venv-gpu/bin/python -m v6.sft_mix \
  --source ultra=v6/data/sft_ultrachat_spread_50k \
  --source oasst=v6/data/sft_oasst_english --output v6/data/sft_mixed_50k
OMP_NUM_THREADS=4 v6/.venv-gpu/bin/python -m v6.sft_train \
  --base v6/runs/full_1p76b_optimized/last.pt --data v6/data/sft_mixed_50k \
  --run v6/runs/sft_mixed_50k --config v6/configs/sft_mixed.json
```

Each new SFT run saves both the latest and the lowest-validation-loss
checkpoint. Use a new output directory for each experiment. To try the mixed
checkpoint locally

```bash
v6/.venv-gpu/bin/python -m v6.chat \
  --checkpoint v6/runs/sft_mixed_50k/best.pt \
  --tokenizer v6/data/tokenizer_pilot/bpe_16384.json
```

## Continued pretraining experiment

The [report](experiments/continued_254m_summary.json) compares the original
model with a continuation trained on 254,083,072 additional tokens. The new
FineWeb-Edu slice follows the original 1.8 million documents in the pinned
stream. Exact normalized duplicates of the original splits are excluded.
The model architecture and tokenizer are unchanged. The optimizer and
learning-rate schedule start fresh.

On the same sampled validation windows, original-corpus loss changed from
3.097 to 3.058 and fresh-corpus loss from 3.117 to 3.077. Repeating the same
SFT run reduced UltraChat response loss from 1.758 to 1.750 and OpenAssistant
response loss from 2.285 to 2.274. Generated answers still contain factual
errors and repetition. This experiment does not establish reliable chat
quality or prove that a larger model would perform better.

```bash
v6/.venv-gpu/bin/python -m v6.import_fineweb_continuation \
  --prior-splits v6/data/fineweb_full_splits \
  --output v6/data/fineweb_fresh.jsonl --limit 250000
v6/.venv-gpu/bin/python -m v6.prepare_corpus \
  --input v6/data/fineweb_fresh.jsonl --output v6/data/fineweb_fresh_splits \
  --source 'FineWeb-Edu sample-10BT pinned continuation, exact dedup against original'
v6/.venv-gpu/bin/python -m v6.pack_tokens \
  --corpus v6/data/fineweb_fresh_splits \
  --tokenizer v6/data/tokenizer_pilot/bpe_16384.json \
  --output v6/data/fineweb_fresh_tokens
OMP_NUM_THREADS=4 v6/.venv-gpu/bin/python -m v6.train \
  --model-config v6/configs/baseline.json \
  --train-config v6/configs/continued_train.json \
  --data v6/data/fineweb_fresh_tokens --run v6/runs/continued_254m \
  --init-checkpoint v6/runs/full_1p76b_optimized/last.pt \
  --init-manifest v6/data/fineweb_full_tokens/manifest.json
OMP_NUM_THREADS=4 v6/.venv-gpu/bin/python -m v6.sft_train \
  --base v6/runs/continued_254m/last.pt --data v6/data/sft_mixed_50k \
  --run v6/runs/sft_mixed_50k_continued --config v6/configs/sft_mixed.json
```

For an interrupted continuation, use `--resume` with the same training
configuration and data, omitting the two initialization flags. The original
and continued checkpoints remain separate.

To try the continued model

```bash
v6/.venv-gpu/bin/python -m v6.chat \
  --checkpoint v6/runs/sft_mixed_50k_continued/best.pt \
  --tokenizer v6/data/tokenizer_pilot/bpe_16384.json
```
