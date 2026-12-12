# TensorTonic Solutions

[![CI](https://github.com/RoushanRaj-cmd/TensorTonic-Solutions/actions/workflows/ci.yml/badge.svg)](https://github.com/RoushanRaj-cmd/TensorTonic-Solutions/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

From-scratch NumPy and Python implementations of foundational machine learning optimizers, loss functions, and NLP/RAG primitives from [TensorTonic](https://tensortonic.com), backed by automated `pytest` numerical verification.

## Problem Index

| Category | Problem | Implementation | Notes |
|---|---|---|---|
| **Optimizers** | AdaGrad | [`adagrad-optimizer.py`](adagrad-optimizer/adagrad-optimizer.py) | Per-parameter adaptive squared-gradient accumulator |
| **Optimizers** | Adam | [`adam-optimizer.py`](adam-optimizer/adam-optimizer.py) | Bias-corrected first and second moment updates |
| **Loss Functions** | Cross-Entropy Loss | [`cross-entropy-loss.py`](cross-entropy-loss/cross-entropy-loss.py) | Numerically clipped multi-class log loss |
| **Loss Functions** | Hinge Loss | [`hinge-loss.py`](hinge-loss/hinge-loss.py) | Margin-based classification loss (`mean` / `sum`) |
| **Loss Functions** | Huber Loss | [`huber-loss.py`](huber-loss/huber-loss.py) | Smooth L1/L2 transition controlled by `delta` |
| **Loss Functions** | Mean Squared Error | [`mean-squared-error.py`](mean-squared-error/mean-squared-error.py) | Vectorized L2 regression error |
| **NLP & Metrics** | Perplexity | [`perplexity-computation.py`](perplexity-computation/perplexity-computation.py) | Exponentiated sequence cross-entropy |
| **NLP & Metrics** | Bag of Words | [`bag-of-words.py`](bag-of-words/bag-of-words.py) | Vocabulary frequency encoding |
| **NLP & Metrics** | Sliding Text Chunking | [`text-chunking.py`](text-chunking/text-chunking.py) | Fixed-size overlapping token windows |
| **NLP & Metrics** | Word Frequency Map | [`word-count-dict.py`](word-count-dict/word-count-dict.py) | Corpus-level token frequency dictionary |

## Verification

```bash
pip install pytest numpy ruff
ruff check tests
pytest -v
```
