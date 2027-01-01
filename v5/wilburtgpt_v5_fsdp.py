"""
WilburtGPT v5 -- Pretraining Script (FSDP Edition)
~2.06B parameters | Multi-GPU FSDP (ZeRO-3 equivalent)

Architecture:
    n_embed    = 2560
    n_heads    = 32
    n_kv_heads = 8
    n_layers   = 28
    block_size = 2048
    RoPE θ     = 500,000
    GQA, SwiGLU, RMSNorm, BF16

FSDP shards weights + gradients + optimizer states across ALL GPUs,
so your combined ~28GB is the effective pool (not per-GPU).

Usage:
    torchrun --nproc_per_node=2 wilburtgpt_v5_fsdp.py

    NOTE: Single-GPU mode is not supported in this FSDP variant.
          Use the original wilburtgpt_v5.py for single-GPU runs.

Checkpoint compatibility:
    Checkpoints saved by this script use a consolidated full state dict,
    so they are compatible with the original DDP script and inference scripts.
    If you have an existing DDP checkpoint, it will load fine here.

Dataset:
    FineWeb-Edu (primary) + Wikipedia + BookCorpus
    Download with: python download_datasets_v5.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.distributed.fsdp import (
    FullyShardedDataParallel as FSDP,
    ShardingStrategy,
    MixedPrecision,
    StateDictType,
    FullStateDictConfig,
    OptimStateDictConfig,
)
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from torch.utils.checkpoint import checkpoint as grad_checkpoint
import functools
import os
import math
import time
import numpy as np
import tiktoken
import logging
import contextlib

# ---------------------------------------------------------------------------
# Silence noisy torch.compile / inductor logs
# ---------------------------------------------------------------------------
import torch._dynamo
torch._dynamo.config.suppress_errors = True
logging.getLogger("torch._dynamo").setLevel(logging.CRITICAL)
logging.getLogger("torch._inductor").setLevel(logging.CRITICAL)
logging.getLogger("torch.fx").setLevel(logging.CRITICAL)
logging.getLogger("torch").setLevel(logging.CRITICAL)

# ---------------------------------------------------------------------------
# Performance settings
# ---------------------------------------------------------------------------
torch.set_float32_matmul_precision('high')
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32        = True
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

# ---------------------------------------------------------------------------
# Distributed setup -- FSDP always requires torchrun
# ---------------------------------------------------------------------------
def setup_dist():
    if 'RANK' not in os.environ:
        raise RuntimeError(
            "FSDP requires torchrun. Run with:\n"
            "  torchrun --nproc_per_node=2 wilburtgpt_v5_fsdp.py\n"
            "For single-GPU, use the original wilburtgpt_v5.py instead."
        )
    dist.init_process_group(backend='nccl')
    rank       = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local_rank)
    device    = f'cuda:{local_rank}'
    is_master = (rank == 0)
    return rank, world_size, local_rank, device, is_master

def cleanup_dist():
    if dist.is_initialized():
        dist.destroy_process_group()

rank, world_size, local_rank, device, is_master = setup_dist()

def log(msg):
    if is_master:
        print(msg, flush=True)

# ---------------------------------------------------------------------------
# Hyperparameters
# ---------------------------------------------------------------------------
# Architecture (unchanged from v5)
n_embed    = 2560
n_heads    = 32
n_kv_heads = 8
n_layers   = 28
block_size = 2048
dropout    = 0.0
res_scale  = 1 / math.sqrt(2 * n_layers)
rope_theta = 500_000.0

# Training
# With FSDP, per-GPU memory is ~halved, so you can push batch_size up if needed.
# Effective batch = batch_size * grad_accum * world_size
batch_size        = 4
grad_accum        = 8
learning_rate     = 3e-4
min_learning_rate = 3e-5
max_iters         = 100_000
warmup_iters      = 2_000
eval_interval     = 500
eval_steps        = 10
checkpoint_every  = 2_000
temperature       = 0.8

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_dir            = os.path.dirname(os.path.abspath(__file__))
tokens_path     = os.path.join(_dir, 'wilburtgpt_v5_tokens.npy')
checkpoint_path = os.path.join(_dir, 'wilburtgpt_v5_checkpoint.pt')

# ---------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------
enc        = tiktoken.get_encoding('gpt2')
vocab_size = enc.n_vocab  # 50257
EOT        = enc.encode('<|endoftext|>', allowed_special={'<|endoftext|>'})[0]

def encode(s):
    return enc.encode(s, allowed_special={'<|endoftext|>'})

def decode(tokens):
    return enc.decode(tokens)

# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
if not os.path.exists(tokens_path):
    raise FileNotFoundError(
        f"Token cache not found at {tokens_path}\n"
        f"Run: python download_datasets_v5.py first!"
    )

data         = np.load(tokens_path, mmap_mode='r')
total_tokens = len(data)
n            = int(0.95 * total_tokens)
arange       = np.arange(block_size)

if is_master:
    log(f"Loaded {total_tokens:,} tokens (memory-mapped)")
    log(f"Train: {n:,} | Val: {total_tokens - n:,}")

def get_batch(split):
    start  = 0 if split == 'train' else n
    end    = n if split == 'train' else total_tokens
    length = end - start

    rng = np.random.default_rng(seed=None)
    ix  = rng.integers(0, length - block_size - 1, size=(batch_size,)) + start

    x_np = data[ix[:, None] + arange[None, :]]
    y_np = data[ix[:, None] + arange[None, :] + 1]

    x = torch.from_numpy(x_np.astype(np.int64))
    y = torch.from_numpy(y_np.astype(np.int64))
    return (
        x.pin_memory().to(device, non_blocking=True),
        y.pin_memory().to(device, non_blocking=True)
    )

# ---------------------------------------------------------------------------
# RoPE
# ---------------------------------------------------------------------------
def precompute_rope_freqs(head_dim, max_seq_len, device, theta=500_000.0):
    freqs     = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    positions = torch.arange(max_seq_len, device=device).float()
    freqs     = torch.outer(positions, freqs)
    return torch.cos(freqs), torch.sin(freqs)

def apply_rope(q, k, cos, sin):
    def rotate(x, c, s):
        x1  = x[..., 0::2]
        x2  = x[..., 1::2]
        T   = x.shape[2]
        c_  = c[:T].unsqueeze(0).unsqueeze(0)
        s_  = s[:T].unsqueeze(0).unsqueeze(0)
        out = torch.stack([x1 * c_ - x2 * s_, x1 * s_ + x2 * c_], dim=-1)
        return out.flatten(-2)
    return rotate(q, cos, sin), rotate(k, cos, sin)

# ---------------------------------------------------------------------------
# Model Architecture (identical to v5 DDP)
# ---------------------------------------------------------------------------
class GroupedQueryAttention(nn.Module):
    def __init__(self):
        super().__init__()
        assert n_heads % n_kv_heads == 0
        self.head_dim = n_embed // n_heads
        self.n_rep    = n_heads // n_kv_heads

        self.q_proj = nn.Linear(n_embed, n_heads    * self.head_dim, bias=False)
        self.k_proj = nn.Linear(n_embed, n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(n_embed, n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(n_embed, n_embed,                    bias=False)

        cos, sin = precompute_rope_freqs(self.head_dim, block_size * 2, 'cpu')
        self.register_buffer('rope_cos', cos, persistent=False)
        self.register_buffer('rope_sin', sin, persistent=False)

    def forward(self, x):
        B, T, C = x.shape

        q = self.q_proj(x).view(B, T, n_heads,    self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, n_kv_heads, self.head_dim).transpose(1, 2)

        q, k = apply_rope(q, k, self.rope_cos, self.rope_sin)

        k = k.repeat_interleave(self.n_rep, dim=1)
        v = v.repeat_interleave(self.n_rep, dim=1)

        out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.o_proj(out)


class FeedForward(nn.Module):
    def __init__(self):
        super().__init__()
        hidden    = int(4 * n_embed * 2 / 3)
        hidden    = ((hidden + 63) // 64) * 64
        self.w1   = nn.Linear(n_embed, hidden, bias=False)
        self.w2   = nn.Linear(n_embed, hidden, bias=False)
        self.w3   = nn.Linear(hidden,  n_embed, bias=False)

    def forward(self, x):
        return self.w3(F.silu(self.w1(x)) * self.w2(x))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = GroupedQueryAttention()
        self.ff   = FeedForward()
        self.ln1  = nn.RMSNorm(n_embed)
        self.ln2  = nn.RMSNorm(n_embed)

    def forward(self, x):
        x = x + res_scale * self.attn(self.ln1(x))
        x = x + res_scale * self.ff(self.ln2(x))
        return x


class WilburtGPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, n_embed)
        self.blocks          = nn.ModuleList([Block() for _ in range(n_layers)])
        self.ln_final        = nn.RMSNorm(n_embed)
        self.lm_head         = nn.Linear(n_embed, vocab_size, bias=False)
        self.lm_head.weight  = self.token_embedding.weight  # weight tying

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        x = self.token_embedding(idx)

        # Gradient checkpointing -- recomputes activations during backward.
        # With FSDP, this pairs with parameter sharding for maximum memory savings.
        if self.training:
            for block in self.blocks:
                x = grad_checkpoint(block, x, use_reentrant=False)
        else:
            for block in self.blocks:
                x = block(x)

        x      = self.ln_final(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            B, T, C = logits.shape
            loss = F.cross_entropy(logits.view(B * T, C), targets.view(B * T))

        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temp=0.8, top_p=0.9, rep_penalty=1.3):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                logits, _ = self(idx_cond)
            logits = logits[:, -1, :].float()

            if rep_penalty != 1.0:
                for token_id in set(idx[0].tolist()):
                    if logits[0, token_id] < 0:
                        logits[0, token_id] *= rep_penalty
                    else:
                        logits[0, token_id] /= rep_penalty

            logits = logits / temp

            if top_p < 1.0:
                sorted_logits, sorted_idx = torch.sort(logits, descending=True)
                cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                sorted_idx_remove = cumulative_probs - F.softmax(sorted_logits, dim=-1) > top_p
                sorted_logits[sorted_idx_remove] = float('-inf')
                logits = torch.zeros_like(logits).scatter_(1, sorted_idx, sorted_logits)

            probs    = F.softmax(logits, dim=-1)
            next_tok = torch.multinomial(probs, num_samples=1)
            idx      = torch.cat([idx, next_tok], dim=1)

            if next_tok.item() == EOT:
                break
        return idx

# ---------------------------------------------------------------------------
# Initialize raw model on CPU first, then shard via FSDP.
# Loading the checkpoint BEFORE FSDP wrapping is intentional:
# it lets us load a standard full state dict (from DDP or single-GPU runs)
# without needing any special FSDP deserialization.
# ---------------------------------------------------------------------------
log(f"\nInitializing WilburtGPT v5 (FSDP)...")
raw_model = WilburtGPT()  # stays on CPU until FSDP moves it

total_params = sum(p.numel() for p in raw_model.parameters())

start_iter   = 0
avg_val_loss = 0.0
saved_opt_state = None  # will hold optimizer state from checkpoint if resuming

if os.path.exists(checkpoint_path):
    log(f"Found checkpoint! Loading weights from {checkpoint_path}...")
    ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    raw_model.load_state_dict(ckpt['model'])
    start_iter      = ckpt.get('iter', 0)
    saved_opt_state = ckpt.get('optimizer', None)  # defer until after FSDP wrap
    log(f"Resuming from step {start_iter:,}")
else:
    log("No checkpoint found, starting fresh.")

# ---------------------------------------------------------------------------
# FSDP wrapping
#
# ShardingStrategy.FULL_SHARD is the ZeRO-3 equivalent:
#   - Parameters are sharded across all GPUs (gathered only for forward/backward)
#   - Gradients are reduced+scattered (each rank owns a shard)
#   - Optimizer states are per-shard (each rank only updates its own shard)
#
# auto_wrap_policy tells FSDP to wrap each Block independently, so parameters
# are gathered/freed layer-by-layer rather than the whole model at once.
# This is critical for keeping peak VRAM low during forward/backward.
# ---------------------------------------------------------------------------
bf16_policy = MixedPrecision(
    param_dtype=torch.bfloat16,
    reduce_dtype=torch.bfloat16,
    buffer_dtype=torch.bfloat16,
)

wrap_policy = functools.partial(
    transformer_auto_wrap_policy,
    transformer_layer_cls={Block},
)

log("Wrapping model with FSDP (FULL_SHARD)...")
model = FSDP(
    raw_model,
    sharding_strategy=ShardingStrategy.FULL_SHARD,
    auto_wrap_policy=wrap_policy,
    mixed_precision=bf16_policy,
    device_id=local_rank,   # FSDP moves the model to GPU for us
    use_orig_params=True,   # required for torch.compile compatibility
)
log("FSDP wrapping complete.")

# ---------------------------------------------------------------------------
# Optimizer -- must be created AFTER FSDP wrapping.
# FSDP replaces the original parameters with sharded views; an optimizer
# created before wrapping would point to the wrong tensors.
#
# Note: bitsandbytes 8-bit AdamW has known issues with FSDP due to how
# FSDP manages parameter storage. Using standard fused AdamW here instead.
# With FSDP sharding, optimizer state is already split across GPUs, so
# per-rank optimizer memory is ~1/world_size of the full AdamW state.
# ---------------------------------------------------------------------------
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=learning_rate,
    weight_decay=0.1,
    betas=(0.9, 0.95),
    fused=True,
)

# Restore optimizer state from checkpoint if resuming.
# FSDP.scatter_full_optim_state_dict re-shards a full optimizer state dict
# into per-rank shards to match the current FSDP configuration.
if saved_opt_state is not None:
    log("Restoring optimizer state...")
    sharded_osd = FSDP.scatter_full_optim_state_dict(saved_opt_state, model)
    optimizer.load_state_dict(sharded_osd)
    log("Optimizer state restored.")

# ---------------------------------------------------------------------------
# torch.compile -- after FSDP wrapping, requires use_orig_params=True above
# ---------------------------------------------------------------------------
USE_COMPILE = True
if USE_COMPILE:
    log("Compiling model with torch.compile (first run ~5-10 min)...")
    model = torch.compile(model)
    log("torch.compile enabled!")

# ---------------------------------------------------------------------------
# LR schedule -- cosine with warmup (unchanged)
# ---------------------------------------------------------------------------
def get_lr(step):
    if step < warmup_iters:
        return learning_rate * step / max(warmup_iters, 1)
    if step >= max_iters:
        return min_learning_rate
    decay = (step - warmup_iters) / (max_iters - warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay))
    return min_learning_rate + coeff * (learning_rate - min_learning_rate)

def format_time(s):
    if s < 120:    return f"{s:.0f}s"
    if s < 7200:   return f"{s/60:.0f}m"
    if s < 86400:  return f"{s/3600:.1f}h"
    return f"{s/86400:.1f}d"

# ---------------------------------------------------------------------------
# Print config
# ---------------------------------------------------------------------------
effective_batch = batch_size * grad_accum * world_size
tokens_per_step = effective_batch * block_size

log(f"\n{'='*65}")
log(f"  WilburtGPT v5 (FSDP Edition)")
log(f"{'='*65}")
log(f"  Parameters:      {total_params/1e9:.3f}B ({total_params:,})")
log(f"  Architecture:    n_embed={n_embed} | n_heads={n_heads}/{n_kv_heads} | n_layers={n_layers}")
log(f"  Context:         {block_size} tokens")
log(f"  RoPE θ:          {rope_theta:,.0f}")
log(f"  GPUs:            {world_size}")
log(f"  Sharding:        FULL_SHARD (ZeRO-3 equivalent)")
log(f"  Batch:           {batch_size} x {grad_accum} accum x {world_size} GPUs = {effective_batch} effective")
log(f"  Tokens/step:     {tokens_per_step:,}")
log(f"  Max iters:       {max_iters:,}")
log(f"  LR:              {learning_rate} → {min_learning_rate}")
log(f"  Optimizer:       Fused AdamW (FSDP-sharded)")
log(f"  torch.compile:   {'ON' if USE_COMPILE else 'OFF'}")
log(f"  Grad checkpoint: ON")
log(f"  Precision:       BF16")
log(f"{'='*65}\n")

# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------
if start_iter < max_iters:
    log(f"Training from step {start_iter:,} to {max_iters:,}...\n")
    model.train()

    train_start    = time.time()
    interval_start = time.time()

    for i in range(start_iter, max_iters):
        lr = get_lr(i)
        for pg in optimizer.param_groups:
            pg['lr'] = lr

        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0

        for accum_step in range(grad_accum):
            x, y = get_batch('train')

            # FSDP no_sync: suppresses the all-reduce/reduce-scatter on
            # non-final accumulation steps, just like DDP's no_sync.
            is_last_step = (accum_step == grad_accum - 1)
            ctx = contextlib.nullcontext() if is_last_step else model.no_sync()

            with ctx:
                with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                    _, loss = model(x, y)
                    loss    = loss / grad_accum
                loss.backward()
                accum_loss += loss.item()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        # Eval and logging
        if (i + 1) % eval_interval == 0:
            model.eval()
            val_losses = []
            with torch.no_grad():
                for _ in range(eval_steps):
                    val_x, val_y = get_batch('val')
                    with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                        _, val_loss = model(val_x, val_y)
                    val_losses.append(val_loss.item())
            avg_val_loss = sum(val_losses) / len(val_losses)
            model.train()

            # Average metrics across ranks
            loss_tensor = torch.tensor([accum_loss, avg_val_loss], device=device)
            dist.all_reduce(loss_tensor, op=dist.ReduceOp.AVG)
            accum_loss, avg_val_loss = loss_tensor.tolist()

            if is_master:
                now           = time.time()
                interval_time = now - interval_start
                elapsed       = now - train_start
                steps_done    = (i + 1) - start_iter
                steps_left    = max_iters - (i + 1)
                secs_per_step = elapsed / steps_done
                eta           = secs_per_step * steps_left
                interval_start = now

                tokens_seen = steps_done * tokens_per_step
                log(
                    f"Step {i+1:7,} | "
                    f"train: {accum_loss:.4f} | "
                    f"val: {avg_val_loss:.4f} | "
                    f"lr: {lr:.2e} | "
                    f"tokens: {tokens_seen/1e9:.2f}B | "
                    f"interval: {format_time(interval_time)} | "
                    f"ETA: {format_time(eta)}"
                )

        # Checkpoint
        # FSDP requires gathering the full state dict across all ranks before
        # saving. FullStateDictConfig(offload_to_cpu=True) avoids peak VRAM
        # spike by streaming shards to CPU on rank 0 as they are gathered.
        if (i + 1) % checkpoint_every == 0:
            log(f"Saving checkpoint at step {i+1:,}...")

            save_cfg = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
            opt_cfg  = OptimStateDictConfig(offload_to_cpu=True, rank0_only=True)

            with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, save_cfg, opt_cfg):
                model_state = model.state_dict()
                opt_state   = FSDP.optim_state_dict(model, optimizer)

            # Only rank 0 writes to disk; other ranks have empty dicts
            if is_master:
                torch.save({
                    'iter':      i + 1,
                    'model':     model_state,
                    'optimizer': opt_state,
                    'val_loss':  avg_val_loss,
                    'config': {
                        'n_embed': n_embed, 'n_heads': n_heads,
                        'n_kv_heads': n_kv_heads, 'n_layers': n_layers,
                        'block_size': block_size, 'vocab_size': vocab_size,
                    }
                }, checkpoint_path)
                log(f"Checkpoint saved at step {i+1:,}!")

            # Barrier: ensure all ranks wait until rank 0 finishes writing
            dist.barrier()

    log("\nPretraining complete!")

# ---------------------------------------------------------------------------
# Interactive prompt mode
#
# With FSDP the model is sharded across GPUs. To run inference interactively
# after training, all ranks participate in the forward pass, but only rank 0
# prints output. Alternatively, use the original wilburtgpt_v5.py to load
# the saved checkpoint on a single GPU for prompting.
# ---------------------------------------------------------------------------
if is_master:
    log("\n--- WilburtGPT v5 (FSDP) ready for prompting ---")
    log("All ranks participate in generation. Only rank 0 prints output.")
    log("Commands: 'quit' | 'temp X' | 'len X' | anything else = prompt\n")

model.eval()
cur_temp = temperature
cur_len  = 300
cur_topp = 0.9
cur_rep  = 1.3

# Barrier so all ranks enter the prompt loop together
dist.barrier()

while True:
    if is_master:
        user_input = input("Prompt: ").strip()
    else:
        user_input = ""

    # Broadcast prompt from rank 0 to all ranks so everyone runs forward()
    input_list = [user_input]
    dist.broadcast_object_list(input_list, src=0)
    user_input = input_list[0]

    if not user_input:
        continue
    if user_input.lower() == 'quit':
        break
    elif user_input.startswith('temp '):
        cur_temp = float(user_input.split()[1]); continue
    elif user_input.startswith('len '):
        cur_len = int(user_input.split()[1]); continue

    tokens  = encode(user_input)
    context = torch.tensor(tokens, dtype=torch.long, device=device).unsqueeze(0)

    with FSDP.summon_full_params(model, writeable=False):
        output = model.module.generate(context, cur_len, cur_temp, cur_topp, cur_rep)[0].tolist() \
                 if hasattr(model, 'module') else \
                 model.generate(context, cur_len, cur_temp, cur_topp, cur_rep)[0].tolist()

    if is_master:
        print(f"\n{decode(output)}\n")

cleanup_dist()
