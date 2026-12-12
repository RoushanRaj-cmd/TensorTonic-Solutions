"""Automated numerical verification for every from-scratch TensorTonic implementation."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent


def _load(rel_path: str):
    path = ROOT / rel_path
    spec = importlib.util.spec_from_file_location(path.stem.replace("-", "_"), path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def test_adagrad_step():
    mod = _load("adagrad-optimizer/adagrad-optimizer.py")
    w_new, G_new = mod.adagrad_step([1.0, 2.0], [0.5, -0.5], [0.0, 0.0], lr=0.1, eps=1e-8)
    assert np.allclose(G_new, [0.25, 0.25])
    assert np.allclose(w_new, [0.9, 2.1], atol=1e-5)


def test_adam_step():
    mod = _load("adam-optimizer/adam-optimizer.py")
    p_new, m_new, v_new = mod.adam_step([1.0], [0.2], [0.0], [0.0], t=1, lr=0.01)
    assert np.allclose(m_new, [0.02])
    assert np.allclose(v_new, [0.00004])
    assert np.allclose(p_new, [0.99], atol=1e-4)


def test_cross_entropy_loss():
    mod = _load("cross-entropy-loss/cross-entropy-loss.py")
    loss = mod.cross_entropy_loss([0, 2], [[0.7, 0.2, 0.1], [0.1, 0.1, 0.8]])
    expected = -0.5 * (np.log(0.7) + np.log(0.8))
    assert np.isclose(loss, expected)


def test_hinge_loss():
    mod = _load("hinge-loss/hinge-loss.py")
    assert np.isclose(mod.hinge_loss([1, -1], [0.5, -2.0], margin=1.0, reduction="mean"), 0.25)
    assert np.isclose(mod.hinge_loss([1, -1], [0.5, -2.0], margin=1.0, reduction="sum"), 0.5)
    with pytest.raises(ValueError):
        mod.hinge_loss([1], [0.5], reduction="invalid")


def test_huber_loss():
    mod = _load("huber-loss/huber-loss.py")
    # |e| = 0.5 (<=1) -> 0.125; |e| = 3.0 (>1) -> 2.5; mean = 1.3125
    assert np.isclose(mod.huber_loss([0.0, 0.0], [0.5, 3.0], delta=1.0), 1.3125)


def test_mean_squared_error():
    mod = _load("mean-squared-error/mean-squared-error.py")
    assert np.isclose(mod.mean_squared_error([2.0, 4.0], [1.0, 2.0]), 2.5)


def test_perplexity():
    mod = _load("perplexity-computation/perplexity-computation.py")
    ppl = mod.perplexity([[0.5, 0.5], [0.25, 0.75]], [0, 0])
    assert np.isclose(ppl, np.exp(-0.5 * (np.log(0.5) + np.log(0.25))))


def test_bag_of_words():
    mod = _load("bag-of-words/bag-of-words.py")
    vec = mod.bag_of_words_vector(["cat", "dog", "cat"], ["cat", "bird", "dog"])
    assert vec.tolist() == [2, 0, 1]


def test_text_chunking():
    mod = _load("text-chunking/text-chunking.py")
    chunks = mod.text_chunking([1, 2, 3, 4, 5], chunk_size=3, overlap=1)
    assert chunks == [[1, 2, 3], [3, 4, 5]]


def test_word_count_dict():
    mod = _load("word-count-dict/word-count-dict.py")
    counts = mod.word_count_dict([["hello", "world"], ["hello", "ml"]])
    assert counts == {"hello": 2, "world": 1, "ml": 1}
