# TensorTonic Solutions

[![CI](https://github.com/RoushanRaj-cmd/TensorTonic-Solutions/actions/workflows/ci.yml/badge.svg)](https://github.com/RoushanRaj-cmd/TensorTonic-Solutions/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

From-scratch NumPy and Python implementations of foundational machine learning optimizers, loss functions, and NLP/RAG primitives from [TensorTonic](https://tensortonic.com). Every algorithm is implemented directly from its mathematical definition without autograd frameworks and verified against analytical ground truth in `tests/test_solutions.py`.

---

## Architecture & Verification Flow

```mermaid
---
config:
  flowchart:
    htmlLabels: false
    padding: 18
---
flowchart TB
    OPT["Optimizers\nAdam & AdaGrad"] --> TEST["Pytest Verification\ntests/test_solutions.py"]
    LOSS["Loss Functions\nCE / Hinge / Huber / MSE"] --> TEST
    NLP["NLP Primitives\nPerplexity / BoW / Chunk"] --> TEST
    TEST --> CI["GitHub Actions CI\nRuff + Pytest"]
```

---

## Implemented Primitives

| Category | Problem | Implementation | Mathematical / Algorithmic Summary |
|---|---|---|---|
| **Optimizers** | AdaGrad | [`adagrad-optimizer.py`](adagrad-optimizer/adagrad-optimizer.py) | Accumulates per-parameter squared gradients $G_t = G_{t-1} + g_t^2$ and scales steps by $\eta / \sqrt{G_t + \epsilon}$. |
| **Optimizers** | Adam | [`adam-optimizer.py`](adam-optimizer/adam-optimizer.py) | Maintains exponential moving averages $m_t, v_t$ with bias corrections $\hat{m}_t, \hat{v}_t$ for adaptive moment updates. |
| **Loss Functions** | Cross-Entropy Loss | [`cross-entropy-loss.py`](cross-entropy-loss/cross-entropy-loss.py) | Clips predicted probabilities to $[10^{-15}, 1.0]$ to prevent $\log(0)$ overflow and averages $-\log p_{y_i}$. |
| **Loss Functions** | Hinge Loss | [`hinge-loss.py`](hinge-loss/hinge-loss.py) | Margin-based classification objective $\max(0, m - y \cdot \hat{y})$ supporting `mean` and `sum` reductions. |
| **Loss Functions** | Huber Loss | [`huber-loss.py`](huber-loss/huber-loss.py) | Quadratic for $|e| \le \delta$ and linear $\delta(|e| - 0.5\delta)$ beyond $\delta$ for outlier robustness. |
| **Loss Functions** | Mean Squared Error | [`mean-squared-error.py`](mean-squared-error/mean-squared-error.py) | Vectorized $\frac{1}{N}\sum (\hat{y}_i - y_i)^2$ regression objective. |
| **NLP & Metrics** | Perplexity | [`perplexity-computation.py`](perplexity-computation/perplexity-computation.py) | Computes $\exp\left(-\frac{1}{N}\sum \log P(w_i)\right)$ over token probability distributions. |
| **NLP & Metrics** | Bag of Words | [`bag-of-words.py`](bag-of-words/bag-of-words.py) | Encodes token streams into fixed-width integer vocabulary frequency vectors. |
| **NLP & Metrics** | Sliding Text Chunking | [`text-chunking.py`](text-chunking/text-chunking.py) | Splits token sequences into fixed-size chunks with configurable overlap stride `chunk_size - overlap` (used in RAG pipelines). |
| **NLP & Metrics** | Word Frequency Map | [`word-count-dict.py`](word-count-dict/word-count-dict.py) | Builds corpus-level global token frequency dictionaries across tokenized sentences. |

## Verification

```bash
pip install pytest numpy ruff
ruff check tests
pytest -v
```
