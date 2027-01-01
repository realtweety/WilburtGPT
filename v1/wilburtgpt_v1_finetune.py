import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import json
import tiktoken

# ---------------------------------------------------------------------------
# WilburtGPT -- Instruction Fine-Tuning (Alpaca)
# Loads the pretrained base model and fine-tunes it on instruction/response pairs.
# Run this AFTER pretraining with wilburt_ai_custom_model.py
# ---------------------------------------------------------------------------

# Must match base model architecture exactly
block_size  = 256
n_embed     = 512
n_heads     = 8
n_layers    = 10
dropout     = 0.1
temperature = 0.8
device      = 'cuda' if torch.cuda.is_available() else 'cpu'

# Fine-tuning hyperparameters -- lower LR than pretraining, fewer steps
# We don't want to overwrite what the model already knows, just nudge it
ft_learning_rate = 1e-4
ft_batch_size    = 8
ft_max_iters     = 10000  # 10k steps for better instruction following
ft_eval_interval = 500
ft_warmup_iters  = 200

_dir              = os.path.dirname(os.path.abspath(__file__))
base_checkpoint   = os.path.join(_dir, 'wilburtgpt_checkpoint.pt')
ft_checkpoint     = os.path.join(_dir, 'wilburtgpt_ft_checkpoint.pt')
alpaca_path       = os.path.join(_dir, 'alpaca_data.json')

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

# ---------------------------------------------------------------------------
# Format Alpaca examples into instruction/response prompt
# ---------------------------------------------------------------------------
def format_example(example):
    instruction = example['instruction'].strip()
    inp         = example.get('input', '').strip()
    output      = example['output'].strip()

    if inp:
        prompt = (
            f"### Instruction:\n{instruction}\n\n"
            f"### Input:\n{inp}\n\n"
            f"### Response:\n{output}"
        )
    else:
        prompt = (
            f"### Instruction:\n{instruction}\n\n"
            f"### Response:\n{output}"
        )
    return prompt

# ---------------------------------------------------------------------------
# Load and tokenize Alpaca dataset
# ---------------------------------------------------------------------------
print(f"Loading Alpaca dataset from {alpaca_path}...")
with open(alpaca_path, 'r', encoding='utf-8') as f:
    alpaca_data = json.load(f)

print(f"Loaded {len(alpaca_data):,} examples")
print("Tokenizing Alpaca examples...")

all_tokens = []
for i, example in enumerate(alpaca_data):
    text   = format_example(example) + '<|endoftext|>'
    tokens = encode(text)
    all_tokens.extend(tokens)
    if (i + 1) % 10000 == 0:
        print(f"  {i+1:,}/{len(alpaca_data):,} examples tokenized...")

print(f"Total fine-tuning tokens: {len(all_tokens):,}")

data     = torch.tensor(all_tokens, dtype=torch.long)
n        = int(0.95 * len(data))
ft_train = data[:n]
ft_val   = data[n:]
print(f"Train: {len(ft_train):,} | Val: {len(ft_val):,}\n")

def get_ft_batch(split):
    d  = ft_train if split == 'train' else ft_val
    ix = torch.randint(len(d) - block_size, (ft_batch_size,))
    x  = torch.stack([d[i:i+block_size]   for i in ix])
    y  = torch.stack([d[i+1:i+block_size+1] for i in ix])
    return x.to(device), y.to(device)

# ---------------------------------------------------------------------------
# Model Architecture -- identical to base model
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
        self.lm_head.weight     = self.token_embedding.weight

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

            if rep_penalty != 1.0:
                for token_id in set(idx[0].tolist()):
                    logits[0, token_id] /= rep_penalty

            logits = logits / temp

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
# Load base model
# ---------------------------------------------------------------------------
if not os.path.exists(base_checkpoint):
    raise FileNotFoundError(
        f"Base checkpoint not found at {base_checkpoint}\n"
        f"Train the base model first with wilburt_ai_custom_model.py"
    )

print(f"Loading base model from {base_checkpoint}...")
model     = WilburtGPT().to(device)
base_ckpt = torch.load(base_checkpoint, map_location=device)
model.load_state_dict(base_ckpt['model'])
print(f"Base model loaded! (trained to step {base_ckpt.get('iter', 0):,})")

total_params = sum(p.numel() for p in model.parameters())
print(f"Parameters: {total_params:,}")

# ---------------------------------------------------------------------------
# Fine-tuning setup
# ---------------------------------------------------------------------------
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=ft_learning_rate,
    weight_decay=0.01
)
start_iter = 0

# Resume fine-tuning if checkpoint exists
if os.path.exists(ft_checkpoint):
    print(f"\nFound fine-tune checkpoint! Loading from {ft_checkpoint}")
    ft_ckpt = torch.load(ft_checkpoint, map_location=device)
    model.load_state_dict(ft_ckpt['model'])
    optimizer.load_state_dict(ft_ckpt['optimizer'])
    if 'scaler' in ft_ckpt:
        scaler.load_state_dict(ft_ckpt['scaler'])
    start_iter = ft_ckpt.get('iter', 0)
    print(f"Resuming fine-tuning from step {start_iter}")
else:
    print("\nNo fine-tune checkpoint found, starting fine-tuning from base model.")

def get_lr(step):
    if step < ft_warmup_iters:
        return ft_learning_rate * step / ft_warmup_iters
    progress = (step - ft_warmup_iters) / (ft_max_iters - ft_warmup_iters)
    return ft_learning_rate * 0.5 * (1 + torch.cos(torch.tensor(progress * 3.14159)).item())

print(f"\nFine-tuning from step {start_iter} to {ft_max_iters}...\n")

# Skipping torch.compile -- requires Triton which is Linux-only
# Fine-tuning is short enough that it's not needed here

# ---------------------------------------------------------------------------
# Fine-tuning loop
# ---------------------------------------------------------------------------
model.train()
for i in range(start_iter, ft_max_iters):
    lr = get_lr(i)
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr

    x, y = get_ft_batch('train')

    with torch.amp.autocast('cuda'):
        logits, loss = model(x, y)

    optimizer.zero_grad()
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(optimizer)
    scaler.update()

    if (i + 1) % ft_eval_interval == 0:
        model.eval()
        with torch.no_grad():
            val_x, val_y = get_ft_batch('val')
            with torch.amp.autocast('cuda'):
                _, val_loss = model(val_x, val_y)
        model.train()

        print(f"Step {i+1:4d} | train loss: {loss.item():.4f} | val loss: {val_loss.item():.4f} | lr: {lr:.2e}")

        torch.save({
            'iter':      i + 1,
            'model':     model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'scaler':    scaler.state_dict(),
            'val_loss':  val_loss.item(),
        }, ft_checkpoint)
        print("Checkpoint saved!")

print("\nFine-tuning complete!")
print(f"Fine-tuned model saved to {ft_checkpoint}")

# ---------------------------------------------------------------------------
# Interactive chat mode
# ---------------------------------------------------------------------------
print("\n--- WilburtGPT (Instruction Tuned) is ready! ---")
print("Now responds to instructions instead of just completing text!")
print("Commands: 'quit', 'temp X', 'len X', 'top_p X', 'rep X'\n")

model.eval()
current_temp  = 0.7     # slightly lower default for more focused responses
current_len   = 300
current_top_p = 0.9
current_rep   = 1.3

while True:
    user_input = input("Instruction: ").strip()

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

    # Format as instruction prompt -- model now sees the pattern it was trained on
    prompt  = f"### Instruction:\n{user_input}\n\n### Response:\n"
    tokens  = encode(prompt)
    context = torch.tensor(tokens, dtype=torch.long, device=device).unsqueeze(0)

    with torch.no_grad():
        output_tokens = model.generate(
            context,
            max_new_tokens=current_len,
            temp=current_temp,
            top_p=current_top_p,
            rep_penalty=current_rep
        )[0].tolist()

    # Only show the response part, not the instruction we fed in
    response_tokens = output_tokens[len(tokens):]
    response        = decode(response_tokens)

    # Stop at end of text token if present
    if '<|endoftext|>' in response:
        response = response.split('<|endoftext|>')[0]

    print(f"\nWilburtGPT: {response.strip()}\n")