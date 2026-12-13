"""MiniGPT: a character-level, decoder-only transformer written from scratch in PyTorch.

Trains on whatever text you give it, then continues the text from its first 60 characters.

    python gpt_from_scratch.py --text-file input.txt   # train on a file (multi-line text is fine)
    python gpt_from_scratch.py --text "some text"      # train on a string
    python gpt_from_scratch.py                         # original behaviour: paste the text when prompted
"""

import argparse

import torch
import torch.nn as nn
import torch.nn.functional as F

# Defaults of the original Colab notebook.
MAX_BLOCK_SIZE = 64
BATCH_SIZE = 2
EMBEDDING_DIM = 256
N_HEADS = 4
N_LAYERS = 5
DROPOUT = 0.1
NUM_ITERS = 10000
LEARNING_RATE = 5e-4
PROMPT_CHARS = 60


class CharTokenizer:
    """Character-level tokenizer: one id per distinct character of the training text."""

    def __init__(self, text):
        self.chars = sorted(set(text))
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}
        self.itos = dict(enumerate(self.chars))

    @property
    def vocab_size(self):
        return len(self.chars)

    def encode(self, s):
        return [self.stoi[c] for c in s]

    def decode(self, indices):
        return "".join(self.itos[i] for i in indices)


def choose_block_size(n_tokens, max_block_size=MAX_BLOCK_SIZE):
    """Context length: up to `max_block_size`, shrunk for tiny texts so at least one (x, y) pair fits."""
    if n_tokens < 2:
        raise ValueError("training text must contain at least 2 characters")
    return max(1, min(max_block_size, n_tokens - 2))


def get_batch(data, batch_size, block_size, generator=None):
    """Random contiguous windows `x` and the same windows shifted one character right, `y`."""
    ix = torch.randint(len(data) - block_size, (batch_size,), generator=generator)
    x = torch.stack([data[i : i + block_size] for i in ix])
    y = torch.stack([data[i + 1 : i + block_size + 1] for i in ix])
    return x, y


class SelfAttention(nn.Module):
    """One head of causal (masked) scaled dot-product self-attention."""

    def __init__(self, emb_dim, head_size, dropout=DROPOUT):
        super().__init__()
        self.key = nn.Linear(emb_dim, head_size, bias=False)
        self.query = nn.Linear(emb_dim, head_size, bias=False)
        self.value = nn.Linear(emb_dim, head_size, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)
        q = self.query(x)
        v = self.value(x)
        attn_scores = q @ k.transpose(-2, -1) / (k.shape[-1] ** 0.5)
        mask = torch.tril(torch.ones(T, T, device=x.device))
        attn_scores = attn_scores.masked_fill(mask == 0, float("-inf"))
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        return attn_weights @ v


class TransformerBlock(nn.Module):
    """Pre-LayerNorm transformer block: x + attn(ln1(x)), then x + mlp(ln2(x))."""

    def __init__(self, emb_dim, n_heads, dropout=DROPOUT):
        super().__init__()
        head_size = emb_dim // n_heads
        self.heads = nn.ModuleList([SelfAttention(emb_dim, head_size, dropout) for _ in range(n_heads)])
        self.proj = nn.Linear(emb_dim, emb_dim)
        self.dropout = nn.Dropout(dropout)
        self.ln1 = nn.LayerNorm(emb_dim)
        self.ln2 = nn.LayerNorm(emb_dim)
        self.ff = nn.Sequential(
            nn.Linear(emb_dim, 4 * emb_dim),
            nn.ReLU(),
            nn.Linear(4 * emb_dim, emb_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        h = self.ln1(x)
        attn = torch.cat([head(h) for head in self.heads], dim=-1)
        x = x + self.dropout(self.proj(attn))
        x = x + self.ff(self.ln2(x))
        return x


class MiniGPT(nn.Module):
    """Token + learned position embeddings -> transformer blocks -> final LayerNorm -> next-token logits."""

    def __init__(
        self,
        vocab_size,
        block_size,
        embedding_dim=EMBEDDING_DIM,
        n_heads=N_HEADS,
        n_layers=N_LAYERS,
        dropout=DROPOUT,
    ):
        super().__init__()
        self.block_size = block_size
        self.token_emb = nn.Embedding(vocab_size, embedding_dim)
        self.pos_emb = nn.Embedding(block_size, embedding_dim)
        self.blocks = nn.Sequential(*[TransformerBlock(embedding_dim, n_heads, dropout) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(embedding_dim)
        self.fc = nn.Linear(embedding_dim, vocab_size)

    def forward(self, x):
        B, T = x.shape
        token = self.token_emb(x)
        position = self.pos_emb(torch.arange(T, device=x.device)).unsqueeze(0)
        x = self.blocks(token + position)
        return self.fc(self.ln_f(x))

    @torch.no_grad()
    def generate(self, idx, max_new, temperature=0.0, generator=None):
        """Append `max_new` tokens to `idx` (B, T), one at a time.

        temperature=0 picks the most likely next character (greedy, the original behaviour);
        temperature>0 samples from softmax(logits / temperature).
        """
        self.eval()
        for _ in range(max_new):
            idx_cond = idx[:, -self.block_size :]
            logits = self(idx_cond)[:, -1, :]
            if temperature > 0:
                probs = F.softmax(logits / temperature, dim=-1)
                next_idx = torch.multinomial(probs, num_samples=1, generator=generator)
            else:
                next_idx = logits.argmax(dim=-1, keepdim=True)
            idx = torch.cat([idx, next_idx], dim=1)
        return idx


def train(model, data, num_iters, batch_size, lr=LEARNING_RATE, log_every=1000, generator=None):
    """AdamW on next-character cross-entropy. Returns the per-iteration losses."""
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    vocab_size = model.fc.out_features
    losses = []
    for it in range(num_iters):
        x_batch, y_batch = get_batch(data, batch_size, model.block_size, generator)
        logits = model(x_batch)
        loss = F.cross_entropy(logits.view(-1, vocab_size), y_batch.view(-1))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        if log_every and (it % log_every == 0 or it == num_iters - 1):
            print(f"Iter {it} | Loss {loss.item():.4f}")
    return losses


def read_text(args):
    """Training text from --text-file, --text, or (as originally) an interactive prompt."""
    if args.text_file:
        with open(args.text_file, encoding="utf-8") as f:
            return f.read()
    if args.text is not None:
        return args.text
    return input("Enter your training data: ")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Train a character-level MiniGPT on some text, then generate.")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--text-file", help="UTF-8 text file to train on")
    src.add_argument("--text", help="training text given directly on the command line")
    ap.add_argument("--iters", type=int, default=NUM_ITERS)
    ap.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    ap.add_argument("--lr", type=float, default=LEARNING_RATE)
    ap.add_argument("--block-size", type=int, default=MAX_BLOCK_SIZE, help="maximum context length")
    ap.add_argument("--max-new-tokens", type=int, default=None, help="default: length of the text minus the prompt")
    ap.add_argument("--temperature", type=float, default=0.0, help="0 = greedy decoding (default)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    text = read_text(args)
    tokenizer = CharTokenizer(text)
    data = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    block_size = choose_block_size(len(data), args.block_size)

    torch.manual_seed(args.seed)
    model = MiniGPT(tokenizer.vocab_size, block_size)
    train(model, data, args.iters, args.batch_size, lr=args.lr)

    prompt = text[:PROMPT_CHARS]
    max_new = len(text) - len(prompt) if args.max_new_tokens is None else args.max_new_tokens
    start = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long)
    out = model.generate(start, max_new=max_new, temperature=args.temperature)[0].tolist()
    generated = tokenizer.decode(out)
    print("\nGenerated Text:\n", generated)
    return generated


if __name__ == "__main__":
    main()
