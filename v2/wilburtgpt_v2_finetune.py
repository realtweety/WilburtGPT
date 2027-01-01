import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import json
import tiktoken
import math
import time

# ---------------------------------------------------------------------------
# WilburtGPT v2 -- Instruction Fine-Tuning
# Loads pretrained base model and fine-tunes on Alpaca + Dolly + OpenAssistant
# Produces wilburtgpt_v2_ft_checkpoint.pt
# ---------------------------------------------------------------------------

# Performance
torch.set_float32_matmul_precision('high')
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

# Must match base model exactly
block_size  = 512
n_embed     = 768
n_heads     = 12
n_layers    = 12
dropout     = 0.1
res_scale   = 1 / math.sqrt(2 * n_layers)
device      = 'cuda' if torch.cuda.is_available() else 'cpu'

# Fine-tuning hyperparameters
ft_batch_size    = 8        # smaller batch for fine-tuning
ft_learning_rate = 5e-5     # much lower than pretraining -- gentle nudge
ft_max_iters     = 15000    # enough to learn instruction following
ft_warmup_iters  = 300
ft_eval_interval = 500
temperature      = 0.7      # slightly lower default for more focused responses

# System prompt -- baked into every example so model always knows who it is
SYSTEM_PROMPT = "You are WilburtGPT, a helpful and friendly AI assistant. Answer questions clearly and helpfully."

_dir             = os.path.dirname(os.path.abspath(__file__))
base_checkpoint  = os.path.join(_dir, 'wilburtgpt_v2_checkpoint.pt')
ft_checkpoint    = os.path.join(_dir, 'wilburtgpt_v2_ft_checkpoint.pt')
alpaca_path      = os.path.join(_dir, 'alpaca_data.json')
dolly_path       = os.path.join(_dir, 'dolly_data.json')
oasst_path       = os.path.join(_dir, 'oasst_data.json')

scaler = torch.amp.GradScaler('cuda')
torch.manual_seed(42)

# ---------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------
print("Loading tokenizer...")
enc        = tiktoken.get_encoding('gpt2')
vocab_size = enc.n_vocab

def encode(s):
    return enc.encode(s, allowed_special={'<|endoftext|>'})

def decode(tokens):
    return enc.decode(tokens)

EOT_TOKEN = enc.encode('<|endoftext|>', allowed_special={'<|endoftext|>'})[0]

# ---------------------------------------------------------------------------
# Format examples
# ---------------------------------------------------------------------------
def format_example(example, include_system=True):
    instruction = example.get('instruction', '').strip()
    inp         = example.get('input', '').strip()
    output      = example.get('output', '').strip()

    if not instruction or not output:
        return None

    if include_system:
        if inp:
            prompt = (
                f"### System:\n{SYSTEM_PROMPT}\n\n"
                f"### Instruction:\n{instruction}\n\n"
                f"### Input:\n{inp}\n\n"
                f"### Response:\n"
            )
        else:
            prompt = (
                f"### System:\n{SYSTEM_PROMPT}\n\n"
                f"### Instruction:\n{instruction}\n\n"
                f"### Response:\n"
            )
    else:
        if inp:
            prompt = f"### Instruction:\n{instruction}\n\n### Input:\n{inp}\n\n### Response:\n"
        else:
            prompt = f"### Instruction:\n{instruction}\n\n### Response:\n"

    return prompt, output

# ---------------------------------------------------------------------------
# Load and tokenize datasets with CORRECT response-only loss
# Encode prompt and response separately so we know exact boundary
# ---------------------------------------------------------------------------
def load_dataset(path, name):
    if not os.path.exists(path):
        print(f"  {name} not found at {path}, skipping...")
        return []
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)

print("Loading datasets...")
alpaca = load_dataset(alpaca_path, "Alpaca")
dolly  = load_dataset(dolly_path,  "Dolly")
oasst  = load_dataset(oasst_path,  "OpenAssistant")

all_data = alpaca + dolly + oasst
print(f"Total examples: {len(all_data):,} (Alpaca: {len(alpaca):,} | Dolly: {len(dolly):,} | OASST: {len(oasst):,})")

print("Tokenizing with response-only masking...")
all_tokens = []
all_labels = []
skipped    = 0

for example in all_data:
    result = format_example(example)
    if result is None:
        skipped += 1
        continue

    prompt_text, response_text = result

    # Encode separately -- this is the KEY fix vs v1
    # We know EXACTLY where the response starts
    prompt_tokens   = encode(prompt_text)
    response_tokens = encode(response_text + '<|endoftext|>')

    full_tokens = prompt_tokens + response_tokens

    # Skip examples that are too long
    if len(full_tokens) > block_size:
        skipped += 1
        continue

    # Labels: -100 for prompt tokens (ignored), actual token ids for response
    labels = [-100] * len(prompt_tokens) + response_tokens

    all_tokens.append(full_tokens)
    all_labels.append(labels)

print(f"Tokenized {len(all_tokens):,} examples ({skipped:,} skipped)")

# ---------------------------------------------------------------------------
# Build padded tensors for batch sampling
# ---------------------------------------------------------------------------
print("Building dataset tensors...")

# Flatten into a stream with padding between examples
flat_tokens = []
flat_labels = []

for tokens, labels in zip(all_tokens, all_labels):
    flat_tokens.extend(tokens)
    flat_labels.extend(labels)
    # Separator between examples
    flat_tokens.append(EOT_TOKEN)
    flat_labels.append(-100)

data   = torch.tensor(flat_tokens, dtype=torch.long)
labels = torch.tensor(flat_labels, dtype=torch.long)

n              = int(0.95 * len(data))
train_data     = data[:n]
train_labels   = labels[:n]
val_data       = data[n:]
val_labels     = labels[n:]

print(f"Train tokens: {len(train_data):,} | Val tokens: {len(val_data):,}\n")

arange_cache = torch.arange(block_size)

def get_ft_batch(split):
    d   = train_data   if split == 'train' else val_data
    lbl = train_labels if split == 'train' else val_labels

    ix  = torch.randint(len(d) - block_size - 1, (ft_batch_size,))
    x   = d[ix.unsqueeze(1) + arange_cache]
    y   = lbl[ix.unsqueeze(1) + arange_cache + 1]
    return x.to(device), y.to(device)

# ---------------------------------------------------------------------------
# Model Architecture -- identical to base model
# ---------------------------------------------------------------------------
def precompute_rope_freqs(head_dim, max_seq_len, device, theta=10000.0):
    freqs     = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    positions = torch.arange(max_seq_len, device=device).float()
    freqs     = torch.outer(positions, freqs)
    return torch.polar(torch.ones_like(freqs), freqs)

def apply_rope(q, k, freqs_cis):
    B, n_h, T, hd = q.shape
    q_ = q.float().reshape(B, n_h, T, hd // 2, 2)
    k_ = k.float().reshape(B, n_h, T, hd // 2, 2)
    q_complex = torch.view_as_complex(q_)
    k_complex = torch.view_as_complex(k_)
    freqs     = freqs_cis[:T].unsqueeze(0).unsqueeze(0)
    q_rot     = torch.view_as_real(q_complex * freqs).flatten(3)
    k_rot     = torch.view_as_real(k_complex * freqs).flatten(3)
    return q_rot.type_as(q), k_rot.type_as(k)

class MultiHeadAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv  = nn.Linear(n_embed, 3 * n_embed, bias=False)
        self.proj = nn.Linear(n_embed, n_embed, bias=False)
        self.drop = nn.Dropout(dropout)
        head_dim  = n_embed // n_heads
        freqs     = precompute_rope_freqs(head_dim, block_size * 2, 'cpu')
        self.register_buffer('rope_freqs', freqs, persistent=False)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, T, n_heads, C // n_heads).transpose(1, 2)
        k = k.view(B, T, n_heads, C // n_heads).transpose(1, 2)
        v = v.view(B, T, n_heads, C // n_heads).transpose(1, 2)
        q, k = apply_rope(q, k, self.rope_freqs)
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=dropout if self.training else 0.0, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.drop(self.proj(out))

class FeedForward(nn.Module):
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
        self.attn = MultiHeadAttention()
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
            # ignore_index=-100 masks out instruction tokens -- response only loss!
            loss = F.cross_entropy(logits.view(B * T, C), targets.view(B * T), ignore_index=-100)
        return logits, loss

    def generate(self, idx, max_new_tokens, temp=temperature, top_p=0.9, rep_penalty=1.3):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]
            with torch.amp.autocast('cuda'):
                logits, _ = self(idx_cond)
            logits = logits[:, -1, :]

            if rep_penalty != 1.0:
                score = torch.gather(logits, 1, idx[:, -logits.shape[-1]:] if idx.shape[1] > logits.shape[-1] else idx)
                score = torch.where(score < 0, score * rep_penalty, score / rep_penalty)
                logits.scatter_(1, idx[:, -logits.shape[-1]:] if idx.shape[1] > logits.shape[-1] else idx, score)

            logits = logits / temp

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

            # Stop at end of text token
            if next_tok.item() == EOT_TOKEN:
                break

        return idx

# ---------------------------------------------------------------------------
# Initialize -- load base model
# ---------------------------------------------------------------------------
if not os.path.exists(base_checkpoint):
    raise FileNotFoundError(f"Base checkpoint not found at {base_checkpoint}\nTrain the base model first!")

print(f"Loading base model from {base_checkpoint}...")
model      = WilburtGPT().to(device)
base_ckpt  = torch.load(base_checkpoint, map_location=device, weights_only=False)
model.load_state_dict(base_ckpt['model'])
print(f"Base model loaded! (pretrained to step {base_ckpt.get('iter', 0):,})")

total_params = sum(p.numel() for p in model.parameters())
optimizer    = torch.optim.AdamW(
    model.parameters(),
    lr=ft_learning_rate,
    weight_decay=0.01,
    betas=(0.9, 0.95)
)
start_iter   = 0
avg_val_loss = 0.0

# Resume fine-tuning if checkpoint exists
if os.path.exists(ft_checkpoint):
    print(f"Found fine-tune checkpoint! Loading from {ft_checkpoint}")
    ft_ckpt = torch.load(ft_checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ft_ckpt['model'])
    optimizer.load_state_dict(ft_ckpt['optimizer'])
    if 'scaler' in ft_ckpt:
        scaler.load_state_dict(ft_ckpt['scaler'])
    start_iter = ft_ckpt.get('iter', 0)
    print(f"Resuming fine-tuning from step {start_iter:,}")
else:
    print("No fine-tune checkpoint found, starting from base model.")

def get_lr(step):
    if step < ft_warmup_iters:
        return ft_learning_rate * step / ft_warmup_iters
    progress = (step - ft_warmup_iters) / (ft_max_iters - ft_warmup_iters)
    return ft_learning_rate * 0.5 * (1.0 + math.cos(math.pi * progress))

def format_time(seconds):
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    if h > 0:   return f"{h}h {m}m {s}s"
    elif m > 0: return f"{m}m {s}s"
    else:       return f"{s}s"

print(f"\nWilburtGPT v2 Fine-Tuning!")
print(f"Parameters:    {total_params:,}")
print(f"Device:        {device}")
print(f"Batch size:    {ft_batch_size}")
print(f"Max iters:     {ft_max_iters:,}")
print(f"Datasets:      Alpaca + Dolly + OpenAssistant")
print(f"Loss:          Response-only (instructions masked)\n")

# ---------------------------------------------------------------------------
# Fine-tuning loop
# ---------------------------------------------------------------------------
if start_iter < ft_max_iters:
    print(f"Fine-tuning from step {start_iter:,} to {ft_max_iters:,}...\n")
    model.train()

    train_start  = time.time()
    interval_start = time.time()

    for i in range(start_iter, ft_max_iters):
        lr = get_lr(i)
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr

        x, y = get_ft_batch('train')

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast('cuda'):
            logits, loss = model(x, y)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        if (i + 1) % ft_eval_interval == 0:
            model.eval()
            val_losses = []
            with torch.no_grad():
                for _ in range(5):
                    val_x, val_y = get_ft_batch('val')
                    with torch.amp.autocast('cuda'):
                        _, val_loss = model(val_x, val_y)
                    val_losses.append(val_loss.item())
            avg_val_loss = sum(val_losses) / len(val_losses)
            model.train()

            now            = time.time()
            interval_time  = now - interval_start
            elapsed        = now - train_start
            steps_done     = (i + 1) - start_iter
            steps_left     = ft_max_iters - (i + 1)
            secs_per_step  = elapsed / steps_done if steps_done > 0 else 0
            eta            = secs_per_step * steps_left
            interval_start = now

            print(f"Step {i+1:6,} | train loss: {loss.item():.4f} | val loss: {avg_val_loss:.4f} | lr: {lr:.2e} | interval: {format_time(interval_time)} | ETA: {format_time(eta)}")

        if (i + 1) % 1000 == 0:
            torch.save({
                'iter':      i + 1,
                'model':     model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'scaler':    scaler.state_dict(),
                'val_loss':  avg_val_loss,
            }, ft_checkpoint)
            print(f"Checkpoint saved at step {i+1:,}!")

    print("\nFine-tuning complete!")
    print(f"Fine-tuned model saved to {ft_checkpoint}")

# ---------------------------------------------------------------------------
# Quick test after fine-tuning
# ---------------------------------------------------------------------------
print("\n--- Quick test ---")
model.eval()
test_prompts = [
    "What is 1 plus 1?",
    "Explain what a black hole is.",
    "Write a short poem about the ocean.",
]

for prompt in test_prompts:
    full_prompt = f"### System:\n{SYSTEM_PROMPT}\n\n### Instruction:\n{prompt}\n\n### Response:\n"
    tokens      = encode(full_prompt)
    context     = torch.tensor(tokens, dtype=torch.long, device=device).unsqueeze(0)

    with torch.no_grad():
        output_tokens = model.generate(context, max_new_tokens=150, temp=0.7)[0].tolist()

    response = decode(output_tokens[len(tokens):])
    if '<|endoftext|>' in response:
        response = response.split('<|endoftext|>')[0]

    print(f"\nInstruction: {prompt}")
    print(f"WilburtGPT: {response.strip()}\n")
    print("-" * 60)
