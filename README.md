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

After training, the script feeds in the first 60 characters of the training text and generates the rest.

```bash
pip install -r requirements.txt
python gpt_from_scratch.py --text-file input.txt   # train on a text file (multi-line is fine)
python gpt_from_scratch.py --text "some training text ..."
python gpt_from_scratch.py                         # original behaviour: paste the text when prompted (one line)
```

Optional flags: `--iters`, `--batch-size`, `--lr`, `--block-size`, `--max-new-tokens`, `--temperature`
(0 = greedy, the default) and `--seed` (default 42). Run with `--help` for details.

> Fix since the first version: each block used to replace the residual stream with its LayerNorm
> (`x = ln1(x)`) before adding the attention output. Blocks now compute `x + attn(ln1(x))`, the standard
> pre-LN form, and a final LayerNorm was added. No results were reported for the old version.

## MNIST digit recognition — [`Assignment.py`](Assignment.py)

A fully connected network (784 → 256 → 128 → 10, ReLU) trained with Adam and cross-entropy for 10 epochs, with a
validation pass after each epoch. It reached **97–98 % test accuracy** in the original run, strong for a network with
no convolutions.

```bash
python Assignment.py                       # downloads MNIST to ./data, trains, shows 10 sample predictions
python Assignment.py --save-plot preds.png # or --no-plot on a machine without a display
```

Flags: `--epochs` (10), `--batch-size` (100), `--lr` (0.001), `--data-dir` (`./data`), `--seed` (0). The
train/validation split and initialisation are now seeded, so re-runs give the same numbers.

## Weekly work

| File | Topics |
|---|---|
| [`Week1.py`](Week1.py) | NumPy arrays and vectorized math, Pandas DataFrames, Matplotlib basics |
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

The tests cover the tokenizer, batching, causal masking, the residual stream, generation, a MiniGPT that memorises
a short text, the MNIST training/evaluation loop on synthetic digits, and runs of the three weekly scripts.

## What I took away

- How attention, causal masking and positional information fit together in a decoder-only transformer, by writing
  each piece by hand
- The full training workflow: batching, loss, optimizer steps, validation and test evaluation
- Classic NLP baselines (TF-IDF + Naive Bayes) as a reference point before reaching for deep models

## License

[MIT](LICENSE)
