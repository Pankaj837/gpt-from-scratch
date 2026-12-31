# A Voyage into LLMs — GPT from Scratch (Summer of Code)

![CI](https://github.com/Pankaj837/gpt-from-scratch/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

My work for **Summer of Code (SOC): "A Voyage into LLMs: From Inception to Mastery"**: from NumPy and classic NLP,
through neural networks and an MNIST classifier, to a **decoder-only GPT written from scratch in PyTorch**.

**Pankaj Gurjar** · Chemical Engineering, IIT Bombay

## Capstone: MiniGPT from scratch — [`gpt_from_scratch.py`](gpt_from_scratch.py)

A small autoregressive transformer with no library model code, only `torch.nn` building blocks:

- **Character-level tokenizer** built from the training text (`stoi` / `itos` encode–decode)
- **Token + learned positional embeddings**
- **Multi-head causal self-attention** (lower-triangular mask) inside pre-LayerNorm transformer blocks with
  residual connections and a 4x-wide MLP, plus a final LayerNorm before the output layer
- 5 layers, 4 heads, 256-dim embeddings, context up to 64 characters, dropout 0.1; trained with **AdamW**
  (lr 5e-4, batch 2, 10,000 iterations) on next-character cross-entropy
- `generate()` extends a prompt one character at a time: greedy by default, or temperature sampling

After training, the script feeds in the first 60 characters of the training text and generates the rest. For a long
file, pass `--max-new-tokens`: generating the rest of Tiny Shakespeare (1.1M characters, one forward pass each) takes
many hours on a CPU.

```bash
pip install -r requirements.txt
python gpt_from_scratch.py --text-file input.txt --max-new-tokens 500   # train on a text file (multi-line is fine)
python gpt_from_scratch.py --text "some training text ..."
python gpt_from_scratch.py                         # original behaviour: paste the text when prompted (one line)
```

### Results on held-out text

Trained on the first 90% of [Tiny Shakespeare](https://github.com/karpathy/char-rnn/blob/master/data/tinyshakespeare/input.txt)
(1.1 MB) and scored on the last 10% (111,539 characters), which it never sees. The baseline has no neural network: it
predicts the next character by counting what followed the last few characters in the training text.

| Model | Loss on unseen text | Loss on the first 111,539 training characters |
|---|---:|---:|
| Guessing from counts, 2 characters of context | 2.049 | |
| **Guessing from counts, 4 characters of context (the best of 1 to 5)** | **1.669** | |
| MiniGPT, default settings (batch 2, 10,000 iterations) | 1.782 | 1.617 |
| **MiniGPT, batch 64, 5,000 iterations** | **1.523** | 1.263 |

Loss is in nats per character, lower is better; one run each, seed 42. **The default settings train too little: that model
loses to plain counting.** The second model wins clearly because it sees 16 times more text (64 × 5,000 windows instead of
2 × 10,000). The larger batch alone does not help: with the same amount of text as the default run (batch 64, 312
iterations) it reaches only 2.01.

The second model scores 0.26 better on text it was trained on, but it is not overfitting yet: its loss on the unseen text
was still falling at the end (1.604 after 2,000 iterations, 1.537 after 4,000, 1.520 after 5,000 in a re-run). Part of the
gap is only that the end of the file is harder: a model trained on the middle 80% scores 1.437 on the first 10% and 1.533
on the last 10%, without having seen either.

A sample from the better model, at temperature 0.8:

```
NORTHUMBERLAND:
Villain speak to the queen, the gates your offended,
How so stay to me but not pure of some counsel
```

It has learned the layout of a play, the speakers' names and mostly real words, but not grammar or meaning. To repeat the
second run (needs a GPU):

```bash
python gpt_from_scratch.py --text-file input.txt --val-fraction 0.1 --batch-size 64 --iters 5000 --temperature 0.8 --max-new-tokens 400 --device cuda
```

Optional flags: `--iters`, `--batch-size`, `--lr`, `--block-size`, `--max-new-tokens`, `--temperature`
(0 = greedy, the default), `--val-fraction` (part of the text to hold out, default 0), `--device` (default `cpu`) and
`--seed` (default 42). Run with `--help` for details.

> Fix since the first version: each block used to replace the residual stream with its LayerNorm
> (`x = ln1(x)`) before adding the attention output. Blocks now compute `x + attn(ln1(x))`, the standard
> pre-LN form, and a final LayerNorm was added. No results were reported for the old version.

## MNIST digit recognition — [`Assignment.py`](Assignment.py)

A fully connected network (784 → 256 → 128 → 10, ReLU) trained with Adam and cross-entropy for 10 epochs, with a
validation pass after each epoch. It reached **97–98 % test accuracy** in the original run, and 97.95 % when
re-run with the current code and default seed.

```bash
python Assignment.py                       # downloads MNIST to ./data, trains, shows 10 sample predictions
python Assignment.py --save-plot preds.png # or --no-plot on a machine without a display
```

Flags: `--epochs` (10), `--batch-size` (100), `--lr` (0.001), `--data-dir` (`./data`), `--seed` (0). The
train/validation split and initialisation are seeded, so re-runs on the same machine and library versions give the same
numbers; another setup gave 97.85 %.

## Weekly work

| File | Topics |
|---|---|
| [`Week1.py`](Week1.py) | NumPy arrays, vectorized math and summary statistics, Pandas DataFrames with filtering and group-by |
| [`Week2.py`](Week2.py) | Text cleaning, NLTK tokenization and stop words, TF-IDF features, Naive Bayes sentiment classifier |
| [`Week3-4.py`](Week3-4.py) | Perceptron (AND gate) from scratch, feed-forward networks and gradient descent in PyTorch |
| [`Assignment.py`](Assignment.py) | MNIST classifier (above) |
| [`gpt_from_scratch.py`](gpt_from_scratch.py) | Final project: MiniGPT (above) |

Each weekly file is a plain script: `python Week1.py`, `python Week2.py` (downloads the small NLTK `punkt`,
`punkt_tab` and `stopwords` data on first run), `python Week3-4.py`. Random parts are seeded.

## Tests

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt -r requirements-dev.txt
ruff check . && ruff format --check .
pytest -q   # CPU only, no MNIST or NLTK downloads (synthetic data and stubs)
```

The tests cover the tokenizer, batching, causal masking, the residual stream, generation, the held-out loss and the
counting baseline, attention compared with PyTorch's own, a MiniGPT that memorises a short text, the MNIST
training/evaluation loop on synthetic digits, and runs of the three weekly scripts.

## What I took away

- How attention, causal masking and positional information fit together in a decoder-only transformer, by writing
  each piece by hand
- The full training workflow: batching, loss, optimizer steps, validation and test evaluation
- Classic NLP baselines (TF-IDF + Naive Bayes) as a reference point before reaching for deep models

## License

[MIT](LICENSE)
