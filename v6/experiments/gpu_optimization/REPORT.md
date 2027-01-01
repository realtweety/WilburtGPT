# GPU training optimization investigation

## Recommendation

Use microbatch 8, accumulation 1, fused AdamW and
`torch.compile(mode="default")`. Keep explicit KV expansion for now.
This was the fastest tested reliable configuration on the RTX 4070 Ti SUPER.
The original run remains paused at step 16,000. Its checkpoint and directory
were left untouched by the experiments.

## Measurements

Batch notation is microbatch × accumulation. All runs use 1,024-token
sequences, eight sequences and 8,192 tokens per update. Speedup and time use
the long baseline as reference. Memory columns are peak PyTorch allocated /
reserved GiB, not total device usage. Times extrapolate training-loop
throughput to 1,760,002,048 tokens and exclude startup, validation and saves.

| Configuration | Tokens/sec, mean ± sample SD | Allocated / reserved GiB | Speedup | Projected training | Time saved vs baseline |
|---|---:|---:|---:|---:|---:|
| Baseline, 2 × 4, short | 64,092 ± 391 | 2.94 / 3.12 | 0.98× | 7.63 h | -0.14 h |
| Baseline, 2 × 4, long | 65,316 ± 489 | 2.94 / 3.12 | 1.00× | 7.48 h | -0.00 h |
| 4 × 2, eager | 69,816 ± 538 | 4.33 / 4.73 | 1.07× | 7.00 h | 0.48 h |
| 8 × 1, eager | 65,596 ± 796 | 6.76 / 7.85 | 1.00× | 7.45 h | 0.03 h |
| 4 × 2, native GQA | 70,122 ± 199 | 4.23 / 4.59 | 1.07× | 6.97 h | 0.51 h |
| 4 × 2, fused AdamW | 75,493 ± 1,708 | 4.33 / 4.73 | 1.16× | 6.48 h | 1.01 h |
| 4 × 2, fused, compile default | 108,846 ± 1,102 | 3.25 / 3.52 | 1.67× | 4.49 h | 2.99 h |
| 4 × 2, fused, reduce-overhead | 105,195 ± 697 | 1.44 / 4.31 | 1.61× | 4.65 h | 2.84 h |
| 4 × 2, fused, compile default, long | 109,709 ± 83 | 3.24 / 3.63 | 1.68× | 4.46 h | 3.03 h |
| 8 × 1, fused, compile default, short | 116,259 ± 1,520 | 4.62 / 5.19 | 1.78× | 4.21 h | 3.28 h |
| 8 × 1, fused, compile default, long | 117,784 ± 44 | 4.62 / 5.41 | 1.80× | 4.15 h | 3.33 h |
| 8 × 1, fused, reduce-overhead, long | 112,302 ± 183 | 1.57 / 6.47 | 1.72× | 4.35 h | 3.13 h |

The 100-step runs use three repetitions after eight warmup updates. Other
rows use three repetitions of 40 updates after five warmup updates. Each
repetition restores the same checkpoint weights, optimizer moments, seed and
window position in the same process. Separate processes were used for each
configuration and the long confirmation runs. CUDA is synchronized at timing
boundaries. Timing includes sampling, host-to-device transfer, BF16 forward
and backward, clipping and AdamW. Validation, checkpoint I/O and startup are
excluded. Samples are comparable, but the repetitions are not independent
machine sessions. Desktop GPU activity was small and not eliminated.

## Findings

### Microbatches

Eager batch 4 was faster than 2. Eager batch 8 was close to baseline and
used 7.85 GiB reserved. Compilation changed the tradeoff, making batch 8
the fastest tested combination. The effective batch and schedule remain
unchanged.

### Grouped query attention

Both explicit expansion and native GQA selected Flash Attention in the
CUDA profiler. Native GQA at batch 4 reduced allocated memory slightly,
with about 0.4% higher throughput than explicit expansion. That difference
is too small to justify changing the default. CUDA FP32 and BF16 output,
loss and gradient comparisons matched exactly in the tested short inputs.
The CPU tests also cover causal masking and dropout behavior. Backend
selection can differ on other hardware or with different shapes and dropout.

### Fused AdamW

At batch 4, fused AdamW improved end-to-end throughput from 69.8K to
75.5K tokens/sec in the short comparison. An isolated optimizer benchmark
using the saved moments and fixed gradients measured 13.12 ms per ordinary
update and 4.58 ms per fused update across three 100-update repetitions.
The one-update maximum parameter difference was 5.96e-8. Betas, epsilon,
weight decay groups and learning-rate schedule are unchanged.

### Compilation

Default compilation at batch 8 was faster than reduce-overhead, and reserved
less memory. The initial reduce-overhead attempt failed during backward with
a CUDA graph gradient overwrite error. Preallocating gradient buffers,
keeping them across updates, marking graph steps and cloning validation
losses resolved the tested accumulation and resume paths. Reduce-overhead
still has greater reserved memory and is not recommended here.

A fresh Inductor cache measured 14.47 seconds for the first compiled
training update, versus 0.43 seconds for eager in the baseline benchmark.
The first compiled validation pass took 7.85 seconds, versus 0.10 seconds
when repeated. These include execution and graph setup. The fresh-cache
test did not clear driver or system caches. At the measured throughput
difference, roughly 3.2M tokens, or 390 updates, amortize about 22 seconds
of extra training and validation startup. Additional shapes or recompilation
can increase that cost. Dynamo reported one forward/loss graph and zero
graph breaks for batch 8 BF16.

## Correctness and resume

The full existing suite plus new tests passed, 24 tests total. The actual
checkpoint was used for FP32/BF16 GQA checks, compiled BF16 output and
gradient comparisons, fused optimizer comparison, and a 100-update
trajectory comparison. The latter had validation losses 3.791509 (baseline)
and 3.791492 (optimized), finite weights and matching window positions.
This is a short stability check, not a guarantee of identical long-run
weights. The full effective-batch comparison had loss difference 0.000104
and gradient relative L2 difference 0.01084. BF16 and compilation can
change rounding.

A separate copy of step 16,000 was migrated to batch 8, fused AdamW and
default compilation. Two resumed updates saved and reloaded successfully,
advancing the window position from 128,000 to 128,016. Validation still
used 40 sequences. A reverse migration back to eager ordinary AdamW
also succeeded. Unrelated configuration changes remain rejected.
Checkpoints store unwrapped model weights.

## Wall time and headroom

At the measured long-run rates, the full budget projects to 7.48 hours
eager and 4.15 hours optimized, saving about 3.33 hours of training compute.
For the 1,628,930,048 tokens remaining at step 16,000, the estimates are
6.93 and 3.84 hours, saving about 3.09 hours. Add startup, validation,
checkpoint writes and any interruptions. These projections use short
sustained measurements and can change with thermals and other workloads.

The recommended training benchmark reserved 5.41 GiB in PyTorch, leaving
roughly 9 GiB against the observed 16 GiB device after desktop usage.
Other CUDA allocations and validation graph pools also consume memory.
The original run's desktop usage and allocator behavior can vary. No OOM
was observed in the tested configurations. Keep headroom and monitor the
first resumed validation and checkpoint.

## Code and organization

- `v6/model.py` adds an opt-in native GQA path, preserving the original.
- `v6/train.py` adds independent GQA, fused AdamW and compile-mode flags,
  unwrapped checkpoint saving, and graph-safe handling for reduce-overhead.
  Coordinated microbatch changes are accepted only for shuffled sampling
  with the same effective batch. Validation sequence count is retained.
- `migrate.py` explicitly copies a checkpoint into a new run, checks
  compatibility, records its source hash and adjusts optimizer backend flags.
- `bench.py`, `check_numerics.py`, `check_effective_batch.py`,
  `optimizer_timing.py`, `trajectory.py` and `eval_timing.py` live beside
  the raw JSON measurements in `results/`.
- No dependencies were upgraded. The tested environment was PyTorch
  2.16.0+cu132 with the existing CUDA environment and local C++ compiler.

## Commands

Run from the optimization worktree. These commands create a **new** run
and leave the original checkpoint intact. They do not launch automatically.

```bash
cd /home/wilburt/WilburtGPT-gpu-optim
export PYTHONPATH=.
export OMP_NUM_THREADS=4
export TORCHINDUCTOR_CACHE_DIR=/tmp/wilburt-inductor-cache
PY=/home/wilburt/WilburtGPT/v6/.venv-gpu/bin/python
ROOT=/home/wilburt/WilburtGPT
E=v6/experiments/gpu_optimization
"$PY" -m v6.experiments.gpu_optimization.migrate \
  --source "$ROOT/v6/runs/full_1p76b/last.pt" \
  --destination "$ROOT/v6/runs/full_1p76b_optimized" \
  --config "$E/recommended_train.json"
"$PY" -m v6.train --model-config v6/configs/baseline.json \
  --train-config "$E/recommended_train.json" \
  --data "$ROOT/v6/data/fineweb_full_tokens" \
  --run "$ROOT/v6/runs/full_1p76b_optimized" --resume
```

For a benchmark, use a fresh output filename and a checkpoint that is not
being written. Stop any competing training job before benchmarking.

```bash
"$PY" "$E/bench.py" --checkpoint "$ROOT/v6/runs/full_1p76b/last.pt" \
  --data "$ROOT/v6/data/fineweb_full_tokens" --batch 8 --fused \
  --compile default --warmup 8 --steps 100 --repeats 3 \
  --output /tmp/wilburt-new-benchmark.json
```

These optimizations are worth carrying into v7 as configurable options.
Rebenchmark after architecture, context, hardware or PyTorch changes.
