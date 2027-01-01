import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import tiktoken
import math
import time

# ---------------------------------------------------------------------------
# Global performance settings -- must be set before anything else
# ---------------------------------------------------------------------------
torch.set_float32_matmul_precision('high')  # enables TF32 on Ampere+ -- 20-40% faster matmuls
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

# ---------------------------------------------------------------------------
# WilburtGPT v2
# Major upgrades over v1:
#   - RoPE positional embeddings (no learned position table)
#   - ~100M parameters (up from 57M)
#   - 512 token context window (up from 256)
#   - 12 layers, 12 heads, 768 embed dim (GPT-2 medium scale)
#   - Cleaner architecture throughout
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Hyperparameters
# ~100M params breakdown:
#   token_embedding:  50257 * 768 = 38.6M (shared with lm_head via weight tying)
#   12 blocks of attention + FF:  ~61M
#   Total: ~100M
# ---------------------------------------------------------------------------
batch_size    = 16        # 24 caused VRAM overflow into shared memory -- back to safe 16
grad_accum    = 2         # reduced from 4 -- half the time per step
block_size    = 512
n_embed       = 768
n_heads       = 12
n_layers      = 12
dropout       = 0.1
learning_rate = 3e-4
max_iters     = 160_000
warmup_iters  = 2000
eval_interval = 1000      # reduced eval frequency -- less overhead
temperature   = 0.8
res_scale     = 1 / math.sqrt(2 * n_layers)
device        = 'cuda' if torch.cuda.is_available() else 'cpu'

_dir            = os.path.dirname(os.path.abspath(__file__))
checkpoint_path = os.path.join(_dir, 'wilburtgpt_v2_checkpoint.pt')
tokens_path     = os.path.join(_dir, 'wilburtgpt_v2_tokens.pt')

scaler = torch.amp.GradScaler('cuda')
torch.manual_seed(42)

# ---------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------
print("Loading tokenizer...")
enc        = tiktoken.get_encoding('gpt2')
vocab_size = enc.n_vocab
print(f"Vocab size: {vocab_size:,}")

def encode(s):
    return enc.encode(s, allowed_special={'<|endoftext|>'})

def decode(tokens):
    return enc.decode(tokens)

# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
if os.path.exists(tokens_path):
    print(f"Loading cached tokens from {tokens_path}...")
    data = torch.load(tokens_path)
    print(f"Loaded {len(data):,} tokens from cache!")
else:
    input_path = os.path.join(_dir, 'input.txt')
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"No input.txt found at {input_path}")

    print(f"Loading dataset ({os.path.getsize(input_path)/1e6:.0f}MB)...")
    with open(input_path, 'r', encoding='utf-8', errors='ignore') as f:
        text = f.read()

    print("Tokenizing... (one time only, will be cached after this)")
    chunk_size = 10_000_000
    all_tokens = []
    for i in range(0, len(text), chunk_size):
        chunk = text[i:i+chunk_size]
        all_tokens.extend(encode(chunk))
        print(f"  {min(i+chunk_size, len(text))/1e6:.0f}/{len(text)/1e6:.0f}MB tokenized...")

    data = torch.tensor(all_tokens, dtype=torch.long)
    del text, all_tokens
    print(f"Saving token cache to {tokens_path}...")
    torch.save(data, tokens_path)
    print("Cached! Future runs will load instantly.")

print(f"Total tokens: {len(data):,}")
n          = int(0.9 * len(data))
train_data = data[:n]
val_data   = data[n:]
print(f"Train: {len(train_data):,} | Val: {len(val_data):,}\n")

arange_cache = torch.arange(block_size)  # CPU, matches data tensor

def get_batch(split):
    d  = train_data if split == 'train' else val_data
    ix = torch.randint(len(d) - block_size - 1, (batch_size,))
    x  = d[ix.unsqueeze(1) + arange_cache]
    y  = d[ix.unsqueeze(1) + arange_cache + 1]
    return x.to(device), y.to(device)

# ---------------------------------------------------------------------------
# RoPE -- Rotary Positional Embeddings
# Much better than learned position embeddings:
#   - Generalizes to longer sequences
#   - Better relative position understanding
#   - Used in LLaMA, Mistral, and most modern LLMs
# ---------------------------------------------------------------------------
def precompute_rope_freqs(head_dim, max_seq_len, device, theta=10000.0):
    # Compute the rotation frequencies for each dimension pair
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    positions = torch.arange(max_seq_len, device=device).float()
    freqs = torch.outer(positions, freqs)  # [max_seq_len, head_dim/2]
    # Return as complex numbers for efficient rotation
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)
    return freqs_cis

def apply_rope(q, k, freqs_cis):
    # Reshape to complex for rotation
    B, n_h, T, hd = q.shape
    q_ = q.float().reshape(B, n_h, T, hd // 2, 2)
    k_ = k.float().reshape(B, n_h, T, hd // 2, 2)
    q_complex = torch.view_as_complex(q_)
    k_complex = torch.view_as_complex(k_)
    # Apply rotation
    freqs = freqs_cis[:T].unsqueeze(0).unsqueeze(0)  # [1, 1, T, hd/2]
    q_rot = torch.view_as_real(q_complex * freqs).flatten(3)
    k_rot = torch.view_as_real(k_complex * freqs).flatten(3)
    return q_rot.type_as(q), k_rot.type_as(k)

# ---------------------------------------------------------------------------
# Model Architecture
# ---------------------------------------------------------------------------

class MultiHeadAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv  = nn.Linear(n_embed, 3 * n_embed, bias=False)
        self.proj = nn.Linear(n_embed, n_embed, bias=False)
        self.drop = nn.Dropout(dropout)
        # Register RoPE freqs as buffer -- moves with model.to(device) automatically
        head_dim = n_embed // n_heads
        freqs = precompute_rope_freqs(head_dim, block_size * 2, 'cpu')
        self.register_buffer('rope_freqs', freqs, persistent=False)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)

        q = q.view(B, T, n_heads, C // n_heads).transpose(1, 2)
        k = k.view(B, T, n_heads, C // n_heads).transpose(1, 2)
        v = v.view(B, T, n_heads, C // n_heads).transpose(1, 2)

        # Apply RoPE -- freqs buffer automatically on correct device
        q, k = apply_rope(q, k, self.rope_freqs)

        # Flash Attention with causal mask
        out = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=dropout if self.training else 0.0,
            is_causal=True
        )

        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.drop(self.proj(out))


class FeedForward(nn.Module):
    """SwiGLU feedforward -- used in LLaMA, better than standard GELU FF"""
    def __init__(self):
        super().__init__()
        # SwiGLU uses 2/3 of the normal hidden dim to keep param count similar
        hidden = int(4 * n_embed * 2 / 3)
        hidden = ((hidden + 63) // 64) * 64  # round to multiple of 64 for efficiency
        self.w1   = nn.Linear(n_embed, hidden, bias=False)  # gate
        self.w2   = nn.Linear(n_embed, hidden, bias=False)  # value
        self.w3   = nn.Linear(hidden, n_embed, bias=False)  # output
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        # SwiGLU: silu(gate) * value
        return self.drop(self.w3(F.silu(self.w1(x)) * self.w2(x)))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = MultiHeadAttention()
        self.ff   = FeedForward()
        self.ln1  = nn.RMSNorm(n_embed)   # RMSNorm instead of LayerNorm -- faster, used in LLaMA
        self.ln2  = nn.RMSNorm(n_embed)

    def forward(self, x):
        x = x + res_scale * self.attn(self.ln1(x))
        x = x + res_scale * self.ff(self.ln2(x))
        return x


class WilburtGPT(nn.Module):
    def __init__(self):
        super().__init__()
        # No position embedding table -- RoPE handles positions in attention
        self.token_embedding = nn.Embedding(vocab_size, n_embed)
        self.blocks          = nn.Sequential(*[Block() for _ in range(n_layers)])
        self.ln_final        = nn.RMSNorm(n_embed)
        self.lm_head         = nn.Linear(n_embed, vocab_size, bias=False)

        # Weight tying
        self.lm_head.weight = self.token_embedding.weight

        # Proper weight initialization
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
        x       = self.token_embedding(idx)   # no position embedding -- RoPE does it
        x       = self.blocks(x)
        x       = self.ln_final(x)
        logits  = self.lm_head(x)

        loss = None
        if targets is not None:
            B, T, C = logits.shape
            loss = F.cross_entropy(logits.view(B * T, C), targets.view(B * T))
        return logits, loss

    def generate(self, idx, max_new_tokens, temp=temperature, top_p=0.9, rep_penalty=1.3):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]
            with torch.amp.autocast('cuda'):
                logits, _ = self(idx_cond)
            logits = logits[:, -1, :]

            # Vectorized repetition penalty -- no slow Python loop
            if rep_penalty != 1.0:
                score = torch.gather(logits, 1, idx)
                score = torch.where(score < 0, score * rep_penalty, score / rep_penalty)
                logits.scatter_(1, idx, score)

            # Temperature scaling
            logits = logits / temp

            # Top-p nucleus sampling -- fixed double softmax bug
            if top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                probs_sorted = F.softmax(sorted_logits, dim=-1)           # softmax once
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
optimizer    = torch.optim.AdamW(
    model.parameters(),
    lr=learning_rate,
    weight_decay=0.01,
    betas=(0.9, 0.95)
)

def get_lr(step):
    if step < warmup_iters:
        return learning_rate * step / warmup_iters
    progress = (step - warmup_iters) / (max_iters - warmup_iters)
    return learning_rate * 0.5 * (1.0 + math.cos(math.pi * progress))

start_iter = 0

# Load checkpoint if exists
if os.path.exists(checkpoint_path):
    print(f"Found checkpoint! Loading from {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model'])
    optimizer.load_state_dict(checkpoint['optimizer'])
    if 'scaler' in checkpoint:
        scaler.load_state_dict(checkpoint['scaler'])
    start_iter = checkpoint.get('iter', 0)
    print(f"Resuming from step {start_iter:,}")
else:
    print("No checkpoint found, starting fresh.")

print(f"\nWilburtGPT v2 is alive!")
print(f"Parameters:    {total_params:,}")
print(f"Device:        {device}")
print(f"Vocab size:    {vocab_size:,}")
print(f"Batch size:    {batch_size} x {grad_accum} accum = {batch_size * grad_accum} effective")
print(f"Block size:    {block_size}")
print(f"Max iters:     {max_iters:,}")
print(f"Architecture:  RoPE + SwiGLU + RMSNorm\n")

def format_time(seconds):
    """Convert seconds to a readable string like 1h 23m 45s"""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    if h > 0:
        return f"{h}h {m}m {s}s"
    elif m > 0:
        return f"{m}m {s}s"
    else:
        return f"{s}s"

# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
if start_iter < max_iters:
    print(f"Training from step {start_iter:,} to {max_iters:,}...\n")
    model.train()

    train_start_time  = time.time()
    interval_start    = time.time()
    avg_val_loss      = 0.0

    for i in range(start_iter, max_iters):
        lr = get_lr(i)
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr

        # Gradient accumulation
        optimizer.zero_grad(set_to_none=True)  # frees memory instead of zeroing -- faster
        accum_loss = 0.0

        for micro_step in range(grad_accum):
            x, y = get_batch('train')
            with torch.amp.autocast('cuda'):
                logits, loss = model(x, y)
                loss = loss / grad_accum
            scaler.scale(loss).backward()
            accum_loss += loss.item()

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        if (i + 1) % eval_interval == 0:
            model.eval()
            val_losses = []
            with torch.no_grad():
                for _ in range(5):
                    val_x, val_y = get_batch('val')
                    with torch.amp.autocast('cuda'):
                        _, val_loss = model(val_x, val_y)
                    val_losses.append(val_loss.item())
            avg_val_loss = sum(val_losses) / len(val_losses)
            model.train()

            now           = time.time()
            interval_time = now - interval_start
            elapsed       = now - train_start_time
            steps_done    = (i + 1) - start_iter
            steps_left    = max_iters - (i + 1)
            secs_per_step = elapsed / steps_done if steps_done > 0 else 0
            eta           = secs_per_step * steps_left
            interval_start = now

            print(f"Step {i+1:7,} | train loss: {accum_loss:.4f} | val loss: {avg_val_loss:.4f} | lr: {lr:.2e} | interval: {format_time(interval_time)} | elapsed: {format_time(elapsed)} | ETA: {format_time(eta)}")

        # Checkpoint every 2000 steps -- independent of eval
        if (i + 1) % 2000 == 0:
            torch.save({
                'iter':      i + 1,
                'model':     model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'scaler':    scaler.state_dict(),
                'val_loss':  avg_val_loss if (i + 1) % eval_interval == 0 else 0.0,
            }, checkpoint_path)
            print(f"Checkpoint saved at step {i+1:,}!")

    print("\nTraining complete!")

# ---------------------------------------------------------------------------
# Interactive prompt mode
# ---------------------------------------------------------------------------
print("\n--- WilburtGPT v2 is ready! ---")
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

