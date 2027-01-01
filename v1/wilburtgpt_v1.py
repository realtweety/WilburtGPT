import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import tiktoken

# ---------------------------------------------------------------------------
# Hyperparameters
# ~50M params breakdown:
#   token_embedding:  50257 * 512  = 25.7M (shared with lm_head via weight tying)
#   position_embedding: 256 * 512  = 0.13M
#   8 heads x 10 blocks of attention + FF = ~24M
#   Total: ~50M
# ---------------------------------------------------------------------------
batch_size    = 16       # safe for 16GB VRAM at this model size
block_size    = 256      # context window
n_embed       = 512      # embedding dimension
n_heads       = 8        # attention heads (head_size = 512/8 = 64)
n_layers      = 10       # transformer blocks
dropout       = 0.1
learning_rate = 3e-4
max_iters     = 300_000  # ~1.2B tokens seen total -- right sweet spot for this dataset
warmup_iters  = 1000     # LR warmup steps -- prevents unstable spikes at start
eval_interval = 500
temperature   = 0.8
device        = 'cuda' if torch.cuda.is_available() else 'cpu'

_dir            = os.path.dirname(os.path.abspath(__file__))
checkpoint_path = os.path.join(_dir, 'wilburtgpt_checkpoint.pt')
tokens_path     = os.path.join(_dir, 'wilburtgpt_tokens.pt')  # cached tokenized data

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
# Dataset -- cache tokenized data to avoid re-tokenizing every run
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

def get_batch(split):
    d  = train_data if split == 'train' else val_data
    ix = torch.randint(len(d) - block_size, (batch_size,))
    x  = torch.stack([d[i:i+block_size] for i in ix])
    y  = torch.stack([d[i+1:i+block_size+1] for i in ix])
    return x.to(device), y.to(device)

# ---------------------------------------------------------------------------
# Model Architecture
# ---------------------------------------------------------------------------

class MultiHeadAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv  = nn.Linear(n_embed, 3 * n_embed, bias=False)
        self.proj = nn.Linear(n_embed, n_embed)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)

        q = q.view(B, T, n_heads, C // n_heads).transpose(1, 2)
        k = k.view(B, T, n_heads, C // n_heads).transpose(1, 2)
        v = v.view(B, T, n_heads, C // n_heads).transpose(1, 2)

        # Flash Attention -- uses fused CUDA kernel, much faster + less VRAM
        out = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=dropout if self.training else 0.0,
            is_causal=True
        )

        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.drop(self.proj(out))


class FeedForward(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embed, 4 * n_embed),
            nn.GELU(),
            nn.Linear(4 * n_embed, n_embed),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = MultiHeadAttention()
        self.ff   = FeedForward()
        self.ln1  = nn.LayerNorm(n_embed)
        self.ln2  = nn.LayerNorm(n_embed)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.ff(self.ln2(x))
        return x


class WilburtGPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding    = nn.Embedding(vocab_size, n_embed)
        self.position_embedding = nn.Embedding(block_size, n_embed)
        self.blocks             = nn.Sequential(*[Block() for _ in range(n_layers)])
        self.ln_final           = nn.LayerNorm(n_embed)
        self.lm_head            = nn.Linear(n_embed, vocab_size, bias=False)

        # Weight tying -- lm_head and token_embedding share weights
        self.lm_head.weight = self.token_embedding.weight

        # Initialize weights properly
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
        tok_emb = self.token_embedding(idx)
        pos_emb = self.position_embedding(torch.arange(T, device=device))
        x       = tok_emb + pos_emb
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

            # Repetition penalty -- discourages repeating recently used tokens
            if rep_penalty != 1.0:
                for token_id in set(idx[0].tolist()):
                    logits[0, token_id] /= rep_penalty

            # Temperature scaling
            logits = logits / temp

            # Top-p (nucleus) sampling -- only sample from top p% probability mass
            if top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                sorted_indices_to_remove = cumulative_probs - F.softmax(sorted_logits, dim=-1) > top_p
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
optimizer    = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)

# Cosine annealing with linear warmup
def get_lr(step):
    if step < warmup_iters:
        return learning_rate * step / warmup_iters
    return learning_rate * 0.5 * (1 + torch.cos(torch.tensor(
        (step - warmup_iters) / (max_iters - warmup_iters) * 3.14159
    )).item())

start_iter = 0

# Load checkpoint if exists
if os.path.exists(checkpoint_path):
    print(f"Found checkpoint! Loading from {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model'])
    optimizer.load_state_dict(checkpoint['optimizer'])
    if 'scaler' in checkpoint:
        scaler.load_state_dict(checkpoint['scaler'])
    start_iter = checkpoint.get('iter', 0)
    print(f"Resuming from step {start_iter}")
else:
    print("No checkpoint found, starting fresh.")

print(f"\nWilburtGPT is alive!")
print(f"Parameters:  {total_params:,}")
print(f"Device:      {device}")
print(f"Vocab size:  {vocab_size:,}")
print(f"Batch size:  {batch_size}")
print(f"Block size:  {block_size}")
print(f"Max iters:   {max_iters:,}")

# Compile model -- free 10-30% speed boost on modern GPUs, ~30s first run
print("Compiling model with torch.compile()...")
model = torch.compile(model)
print("Compiled!\n")

# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
if start_iter < max_iters:
    print(f"Training from step {start_iter} to {max_iters:,}...\n")
    model.train()

    for i in range(start_iter, max_iters):
        # Update learning rate with warmup
        lr = get_lr(i)
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr

        x, y = get_batch('train')

        with torch.amp.autocast('cuda'):
            logits, loss = model(x, y)

        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        if (i + 1) % eval_interval == 0:
            model.eval()
            with torch.no_grad():
                val_x, val_y   = get_batch('val')
                with torch.amp.autocast('cuda'):
                    _, val_loss = model(val_x, val_y)
            model.train()

            print(f"Step {i+1:7,} | train loss: {loss.item():.4f} | val loss: {val_loss.item():.4f} | lr: {lr:.2e}")

            torch.save({
                'iter':      i + 1,
                'model':     model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'scaler':    scaler.state_dict(),
                'val_loss':  val_loss.item(),
            }, checkpoint_path)
            print(f"Checkpoint saved!")

    print("\nTraining complete!")

# ---------------------------------------------------------------------------
# Interactive prompt mode
# ---------------------------------------------------------------------------
print("\n--- WilburtGPT is ready! ---")
print("Commands:")
print("  'quit'        -- exit")
print("  'sample'      -- random generation")
print("  'temp X'      -- set temperature (e.g. temp 0.7)")
print("  'len X'       -- set generation length (e.g. len 300)")
print("  'top_p X'     -- set nucleus sampling (e.g. top_p 0.9)")
print("  'rep X'       -- set repetition penalty (e.g. rep 1.3)")
print("  anything else -- use as prompt\n")

model.eval()
current_temp    = temperature
current_len     = 200
current_top_p   = 0.9
current_rep     = 1.3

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
            print(f"Generation length set to {current_len}\n")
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