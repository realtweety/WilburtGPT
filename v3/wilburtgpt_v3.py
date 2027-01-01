import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import tiktoken
import math
import time

# ---------------------------------------------------------------------------
# WilburtGPT v3
# Major upgrades over v2:
#   - 295M parameters (up from 123M)
#   - Grouped Query Attention (GQA) -- 16 query heads, 4 KV heads
#   - BF16 mixed precision (more stable than FP16, no GradScaler needed)
#   - 1024 token context window (up from 512)
#   - RoPE theta 500,000 (up from 10,000 -- better long context)
#   - 8-bit AdamW via bitsandbytes (less VRAM for optimizer states)
#   - Wikipedia + BookCorpus + OpenWebText combined dataset
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Performance settings
# ---------------------------------------------------------------------------
torch.set_float32_matmul_precision('high')
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

# ---------------------------------------------------------------------------
# Hyperparameters
# ~302M params breakdown:
#   token_embedding: 50257 * 1024 = 51.5M (shared with lm_head)
#   20 blocks of GQA + SwiGLU FF = ~250M
#   Total: ~302M
# ---------------------------------------------------------------------------
batch_size    = 4         # guaranteed clean -- no shared memory spillage
grad_accum    = 8         # effective batch = 32
block_size    = 1024      # double v2's context window
n_embed       = 1024      # embedding dimension
n_heads       = 16        # query heads
n_kv_heads    = 4         # GQA key/value heads -- 4x fewer than query heads
n_layers      = 22        # ~295M params -- closest to 300M target
dropout       = 0.1
learning_rate = 3e-4
min_learning_rate = 1e-6
max_iters     = 160_000    # solid training run -- can extend to 100k later if needed
warmup_iters  = 2500
eval_interval = 1000
temperature   = 0.65
res_scale     = 1 / math.sqrt(2 * n_layers)
device        = 'cuda' if torch.cuda.is_available() else 'cpu'

_dir            = os.path.dirname(os.path.abspath(__file__))
checkpoint_path = os.path.join(_dir, 'wilburtgpt_v3_checkpoint.pt')
tokens_path     = os.path.join(_dir, 'wilburtgpt_v3_tokens.pt')

torch.manual_seed(42)

# ---------------------------------------------------------------------------
# 8-bit optimizer via bitsandbytes
# ---------------------------------------------------------------------------
try:
    import bitsandbytes as bnb
    USE_8BIT_OPTIMIZER = True
    print("bitsandbytes found! Using 8-bit AdamW optimizer.")
except ImportError:
    USE_8BIT_OPTIMIZER = False
    print("bitsandbytes not found, using standard AdamW.")

# ---------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------
print("Loading tokenizer...")
enc        = tiktoken.get_encoding('gpt2')
vocab_size = enc.n_vocab
print(f"Vocab size: {vocab_size:,}")

def encode(s):
    return enc.encode(s, allowed_special={''})

def decode(tokens):
    return enc.decode(tokens)

# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
if os.path.exists(tokens_path):
    print(f"Loading cached tokens from {tokens_path}...")
    data = torch.load(tokens_path, weights_only=False)
    print(f"Loaded {len(data):,} tokens from cache!")
else:
    input_path = os.path.join(_dir, 'input.txt')
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"No input.txt found at {input_path}")

    print(f"Loading dataset ({os.path.getsize(input_path)/1e6:.0f}MB)...")
    print("Tokenizing... (one time only, will be cached after this)")

    import numpy as np
    temp_tokens_path = tokens_path + '.tmp.npy'
    chunk_size  = 100_000_000  # 100MB text chunks
    total_size  = os.path.getsize(input_path)
    bytes_read  = 0
    total_count = 0

    # Write tokens incrementally to a temp numpy file
    token_chunks = []
    with open(input_path, 'r', encoding='utf-8', errors='ignore') as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            tokens = encode(chunk)
            token_chunks.append(np.array(tokens, dtype=np.int32))
            total_count += len(tokens)
            bytes_read  += len(chunk.encode('utf-8', errors='ignore'))
            print(f"  {bytes_read/1e6:.0f}/{total_size/1e6:.0f}MB tokenized... ({total_count/1e6:.1f}M tokens)")

    print(f"Concatenating {total_count:,} tokens...")
    all_tokens_np = np.concatenate(token_chunks)
    del token_chunks

    data = torch.tensor(all_tokens_np, dtype=torch.long)
    del all_tokens_np
    print(f"Saving token cache to {tokens_path}...")
    torch.save(data, tokens_path)
    print("Cached! Future runs will load instantly.")

print(f"Total tokens: {len(data):,}")
n          = int(0.9 * len(data))
train_data = data[:n]
val_data   = data[n:]
print(f"Train: {len(train_data):,} | Val: {len(val_data):,}\n")

arange_cache = torch.arange(block_size)

def get_batch(split):
    d  = train_data if split == 'train' else val_data
    ix = torch.randint(len(d) - block_size - 1, (batch_size,))
    x  = d[ix.unsqueeze(1) + arange_cache]
    y  = d[ix.unsqueeze(1) + arange_cache + 1]
    return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)

# ---------------------------------------------------------------------------
# RoPE -- with larger theta for better long context
# ---------------------------------------------------------------------------
def precompute_rope_freqs(head_dim, max_seq_len, device, theta=500000.0):
    freqs     = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    positions = torch.arange(max_seq_len, device=device).float()
    freqs     = torch.outer(positions, freqs)
    return torch.polar(torch.ones_like(freqs), freqs)

def apply_rope(q, k, freqs_cis):
    # q shape: [B, n_heads, T, hd]
    # k shape: [B, n_kv_heads, T, hd] -- different from q in GQA!
    B, n_qh, T, hd = q.shape
    B, n_kh, T, hd = k.shape

    q_ = q.float().reshape(B, n_qh, T, hd // 2, 2)
    k_ = k.float().reshape(B, n_kh, T, hd // 2, 2)

    q_complex = torch.view_as_complex(q_)
    k_complex = torch.view_as_complex(k_)

    freqs = freqs_cis[:T].unsqueeze(0).unsqueeze(0)

    q_rot = torch.view_as_real(q_complex * freqs).flatten(3)
    k_rot = torch.view_as_real(k_complex * freqs).flatten(3)

    return q_rot.type_as(q), k_rot.type_as(k)

# ---------------------------------------------------------------------------
# Model Architecture
# ---------------------------------------------------------------------------

class GroupedQueryAttention(nn.Module):
    """
    Grouped Query Attention (GQA) -- used in LLaMA 2, Mistral
    16 query heads share 4 key/value heads (4 queries per KV head)
    Significantly reduces VRAM for KV cache during training
    """
    def __init__(self):
        super().__init__()
        assert n_heads % n_kv_heads == 0, "n_heads must be divisible by n_kv_heads"
        self.head_dim    = n_embed // n_heads
        self.n_rep       = n_heads // n_kv_heads  # how many Q heads per KV head

        self.q_proj  = nn.Linear(n_embed, n_heads    * self.head_dim, bias=False)
        self.k_proj  = nn.Linear(n_embed, n_kv_heads * self.head_dim, bias=False)
        self.v_proj  = nn.Linear(n_embed, n_kv_heads * self.head_dim, bias=False)
        self.o_proj  = nn.Linear(n_embed, n_embed,                    bias=False)
        self.drop    = nn.Dropout(dropout)

        # RoPE frequencies as registered buffer
        freqs = precompute_rope_freqs(self.head_dim, block_size * 2, 'cpu')
        self.register_buffer('rope_freqs', freqs, persistent=False)

    def forward(self, x):
        B, T, C = x.shape

        q = self.q_proj(x).view(B, T, n_heads,    self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, n_kv_heads, self.head_dim).transpose(1, 2)

        # Apply RoPE to queries and keys
        q, k = apply_rope(q, k, self.rope_freqs)

        # Expand KV heads to match query heads for Flash Attention
        # [B, n_kv_heads, T, hd] -> [B, n_heads, T, hd]
        k = k.repeat_interleave(self.n_rep, dim=1)
        v = v.repeat_interleave(self.n_rep, dim=1)

        # Flash Attention with causal mask
        out = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=dropout if self.training else 0.0,
            is_causal=True
        )

        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.drop(self.o_proj(out))


class FeedForward(nn.Module):
    """SwiGLU feedforward -- same as v2"""
    def __init__(self):
        super().__init__()
        hidden    = int(4 * n_embed * 2 / 3)
        hidden    = ((hidden + 63) // 64) * 64
        self.w1   = nn.Linear(n_embed, hidden, bias=False)
        self.w2   = nn.Linear(n_embed, hidden, bias=False)
        self.w3   = nn.Linear(hidden, n_embed, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return self.drop(self.w3(F.silu(self.w1(x)) * self.w2(x)))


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
        self.blocks          = nn.Sequential(*[Block() for _ in range(n_layers)])
        self.ln_final        = nn.RMSNorm(n_embed)
        self.lm_head         = nn.Linear(n_embed, vocab_size, bias=False)
        self.lm_head.weight  = self.token_embedding.weight
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B, T    = idx.shape
        x       = self.token_embedding(idx)
        x       = self.blocks(x)
        x       = self.ln_final(x)
        logits  = self.lm_head(x)

        loss = None
        if targets is not None:
            B, T, C = logits.shape
            loss = F.cross_entropy(logits.view(B * T, C), targets.view(B * T))
        return logits, loss

    def generate(self, idx, max_new_tokens, temp=temperature, top_p=0.9, rep_penalty=1.1):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                logits, _ = self(idx_cond)
            logits = logits[:, -1, :]

            # Vectorized repetition penalty
            if rep_penalty != 1.0:
                score = torch.gather(logits, 1, idx[:, -logits.shape[-1]:] if idx.shape[1] > logits.shape[-1] else idx)
                score = torch.where(score < 0, score * rep_penalty, score / rep_penalty)
                logits.scatter_(1, idx[:, -logits.shape[-1]:] if idx.shape[1] > logits.shape[-1] else idx, score)

            logits = logits / temp

            # Top-p nucleus sampling
            if top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                probs_sorted     = F.softmax(sorted_logits, dim=-1)
                cumulative_probs = torch.cumsum(probs_sorted, dim=-1)
                sorted_indices_to_remove = cumulative_probs - probs_sorted > top_p
                sorted_logits[sorted_indices_to_remove] = float('-inf')
                logits = torch.zeros_like(logits).scatter_(1, sorted_indices, sorted_logits)

            probs    = F.softmax(logits, dim=-1)
            next_tok = torch.multinomial(probs, num_samples=1)
            idx      = torch.cat([idx, next_tok], dim=1)
        return idx

# ---------------------------------------------------------------------------
# Initialize
# ---------------------------------------------------------------------------
model        = WilburtGPT().to(device)
total_params = sum(p.numel() for p in model.parameters())

# Use 8-bit AdamW if bitsandbytes available, otherwise fused AdamW on Linux
if USE_8BIT_OPTIMIZER:
    optimizer = bnb.optim.AdamW8bit(
        model.parameters(),
        lr=learning_rate,
        weight_decay=0.01,
        betas=(0.9, 0.95)
    )
else:
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=0.01,
        betas=(0.9, 0.95),
        fused=True  # Linux only -- single fused CUDA kernel for optimizer step
    )

start_iter   = 0
avg_val_loss = 0.0

# ---------------------------------------------------------------------------
# Learning rate scheduler
# ---------------------------------------------------------------------------
def get_lr(step):
    if step < warmup_iters:
        return learning_rate * step / warmup_iters
    if step > max_iters:
        return min_learning_rate
    decay_ratio = (step - warmup_iters) / (max_iters - warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_learning_rate + coeff * (learning_rate - min_learning_rate)


def format_time(seconds):
    if seconds < 120:
        return f"{seconds:.0f}s"
    minutes = seconds / 60
    if minutes < 120:
        return f"{minutes:.0f}m"
    hours = minutes / 60
    if hours < 25:
        return f"{hours:.1f}h"
    days = hours / 24
    return f"{days:.1f}d"


# ---------------------------------------------------------------------------
# Load checkpoint BEFORE torch.compile (FIX)
# ---------------------------------------------------------------------------
if os.path.exists(checkpoint_path):
    print(f"Found checkpoint! Loading from {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model'])
    optimizer.load_state_dict(checkpoint['optimizer'])
    start_iter = checkpoint.get('iter', 0)
    print(f"Resuming from step {start_iter:,}")
else:
    print("No checkpoint found, starting fresh.")

# ---------------------------------------------------------------------------
# torch.compile -- AFTER loading checkpoint
# ---------------------------------------------------------------------------
USE_COMPILE = False  # 🔥 TURN THIS OFF FOR STABILITY

if USE_COMPILE:
    try:
        model = torch.compile(model)
        print("torch.compile enabled! Training will be faster.")
    except Exception as e:
        print(f"torch.compile failed, running in eager mode: {e}")
else:
    print("torch.compile disabled for stability.")


print(f"\nWilburtGPT v3 is alive!")
print(f"Parameters:    {total_params:,}")
print(f"Device:        {device}")
print(f"Vocab size:    {vocab_size:,}")
print(f"Batch size:    {batch_size} x {grad_accum} accum = {batch_size * grad_accum} effective")
print(f"Block size:    {block_size}")
print(f"Max iters:     {max_iters:,}")
print(f"Architecture:  RoPE(θ=500k) + GQA({n_heads}q/{n_kv_heads}kv) + SwiGLU + RMSNorm")
print(f"Precision:     BF16")
print(f"Optimizer:     {'8-bit AdamW' if USE_8BIT_OPTIMIZER else 'Fused AdamW'}")
print(f"Min LR:        {min_learning_rate}\n")

# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
if start_iter < max_iters:
    print(f"Training from step {start_iter:,} to {max_iters:,}...\n")
    model.train()

    train_start    = time.time()
    interval_start = time.time()

    for i in range(start_iter, max_iters):
        lr = get_lr(i)
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr

        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0

        for _ in range(grad_accum):
            x, y = get_batch('train')
            # BF16 -- no GradScaler needed unlike FP16
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                logits, loss = model(x, y)
                loss = loss / grad_accum
            loss.backward()
            accum_loss += loss.item()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if (i + 1) % eval_interval == 0:
            model.eval()
            val_losses = []
            with torch.no_grad():
                for _ in range(5):
                    val_x, val_y = get_batch('val')
                    with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                        _, val_loss = model(val_x, val_y)
                    val_losses.append(val_loss.item())
            avg_val_loss = sum(val_losses) / len(val_losses)
            model.train()

            now            = time.time()
            interval_time  = now - interval_start
            elapsed        = now - train_start
            steps_done     = (i + 1) - start_iter
            steps_left     = max_iters - (i + 1)
            secs_per_step  = elapsed / steps_done if steps_done > 0 else 0
            eta            = secs_per_step * steps_left
            interval_start = now

            print(f"Step {i+1:7,} | train loss: {accum_loss:.4f} | val loss: {avg_val_loss:.4f} | lr: {lr:.2e} | interval: {format_time(interval_time)} | elapsed: {format_time(elapsed)} | ETA: {format_time(eta)}")

        if (i + 1) % 1000 == 0:
            torch.save({
                'iter':      i + 1,
                'model':     model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'val_loss':  avg_val_loss,
            }, checkpoint_path)
            print(f"Checkpoint saved at step {i+1:,}!")

    print("\nTraining complete!")

# ---------------------------------------------------------------------------
# Interactive prompt mode
# ---------------------------------------------------------------------------
print("\n--- WilburtGPT v3 is ready! ---")
print("Commands:")
print("  'quit'        -- exit")
print("  'sample'      -- random generation")
print("  'temp X'      -- set temperature (e.g. temp 0.7)")
print("  'len X'       -- set generation length (e.g. len 300)")
print("  'top_p X'     -- set nucleus sampling (e.g. top_p 0.9)")
print("  'rep X'       -- set repetition penalty (e.g. rep 1.3)")
print("  anything else -- use as prompt\n")

model.eval()
current_temp  = temperature
current_len   = 200
current_top_p = 0.9
current_rep   = 1.3

while True:
    user_input = input("Your prompt: ").strip()

    if user_input.lower() == 'quit':
        print("Goodbye!")
        break
    elif user_input.lower().startswith('temp '):
        try:
            current_temp = float(user_input.split()[1])
            print(f"Temperature set to {current_temp}\n")
        except:
            print("Usage: temp 0.7\n")
        continue
    elif user_input.lower().startswith('len '):
        try:
            current_len = int(user_input.split()[1])
            print(f"Length set to {current_len}\n")
        except:
            print("Usage: len 300\n")
        continue
    elif user_input.lower().startswith('top_p '):
        try:
            current_top_p = float(user_input.split()[1])
            print(f"Top-p set to {current_top_p}\n")
        except:
            print("Usage: top_p 0.9\n")
        continue
    elif user_input.lower().startswith('rep '):
        try:
            current_rep = float(user_input.split()[1])
            print(f"Repetition penalty set to {current_rep}\n")
        except:
            print("Usage: rep 1.3\n")
        continue
    elif user_input.lower() == 'sample' or user_input == '':
        context = torch.zeros((1, 1), dtype=torch.long, device=device)
    else:
        tokens  = encode(user_input)
        context = torch.tensor(tokens, dtype=torch.long, device=device).unsqueeze(0)

    with torch.no_grad():
        generated = decode(model.generate(
            context,
            max_new_tokens=current_len,
            temp=current_temp,
            top_p=current_top_p,
            rep_penalty=current_rep
        )[0].tolist())
    print(f"\n{generated}\n")

