# A Voyage into LLMs — GPT from Scratch (Summer of Code)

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
- **Multi-head causal self-attention** (lower-triangular mask) inside transformer blocks with LayerNorm,
  residual connections and a 4x-wide MLP
- 5 layers, 4 heads, 256-dim embeddings, dropout 0.1; trained with **AdamW** on next-character cross-entropy
- `generate()` samples one token at a time from a prompt

```bash
pip install -r requirements.txt
python gpt_from_scratch.py     # paste any training text when prompted; it trains, then generates
```

## MNIST digit recognition — [`Assignment.py`](Assignment.py)

A fully connected network (784 → 256 → 128 → 10, ReLU) trained with Adam and cross-entropy for 10 epochs, with a
validation pass after each epoch. It reaches **97–98 % test accuracy**, strong for a network with no convolutions.

## Weekly work

| File | Topics |
|---|---|
| [`Week1.py`](Week1.py) | NumPy arrays and vectorized math, Pandas DataFrames, Matplotlib basics |
| [`Week2.py`](Week2.py) | Text cleaning, NLTK tokenization and stop words, TF-IDF features, Naive Bayes sentiment classifier |
| [`Week3-4.py`](Week3-4.py) | Perceptron (AND gate) from scratch, feed-forward networks and gradient descent in PyTorch |
| [`Assignment.py`](Assignment.py) | MNIST classifier (above) |
| [`gpt_from_scratch.py`](gpt_from_scratch.py) | Final project: MiniGPT (above) |

## What I took away

- How attention, causal masking and positional information fit together in a decoder-only transformer, by writing
  each piece by hand
- The full training workflow: batching, loss, optimizer steps, validation and test evaluation
- Classic NLP baselines (TF-IDF + Naive Bayes) as a reference point before reaching for deep models

## License

[MIT](LICENSE)
