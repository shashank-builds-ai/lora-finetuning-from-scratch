import numpy as np
import pytest

from lora_finetuning.autodiff import Tensor, cross_entropy, embedding


def numeric_grad(fn, x, eps=1e-6):
    grad = np.zeros_like(x)
    it = np.nditer(x, flags=["multi_index"])
    while not it.finished:
        idx = it.multi_index
        orig = x[idx]
        x[idx] = orig + eps
        plus = fn(x)
        x[idx] = orig - eps
        minus = fn(x)
        x[idx] = orig
        grad[idx] = (plus - minus) / (2 * eps)
        it.iternext()
    return grad


def check(fn, x):
    t = Tensor(x.copy(), requires_grad=True)
    out = fn(t)
    out.sum().backward() if out.data.size > 1 else out.backward()
    expected = numeric_grad(lambda arr: float(fn(Tensor(arr)).data.sum()), x.copy())
    np.testing.assert_allclose(t.grad, expected, rtol=1e-4, atol=1e-6)


rng = np.random.default_rng(0)


def test_matmul_grad():
    w = rng.normal(size=(4, 3))
    check(lambda t: t @ Tensor(w), rng.normal(size=(2, 4)))


def test_matmul_batched_broadcast_grad():
    w = rng.normal(size=(4, 3))
    check(lambda t: t @ Tensor(w), rng.normal(size=(2, 5, 4)))


def test_add_broadcast_grad():
    bias = rng.normal(size=(3,))
    check(lambda t: t + Tensor(bias), rng.normal(size=(2, 3)))


def test_mul_broadcast_grad():
    scale = rng.normal(size=(1, 3))
    check(lambda t: t * Tensor(scale), rng.normal(size=(2, 3)))


def test_softmax_grad():
    check(lambda t: t.softmax(), rng.normal(size=(3, 4)))


def test_gelu_grad():
    check(lambda t: t.gelu(), rng.normal(size=(3, 4)))


def test_layernorm_grad():
    gamma = Tensor(rng.normal(1, 0.1, 4), requires_grad=True)
    beta = Tensor(rng.normal(0, 0.1, 4), requires_grad=True)
    x = rng.normal(size=(3, 4))
    t = Tensor(x.copy(), requires_grad=True)
    t.layernorm(gamma, beta).sum().backward()
    expected = numeric_grad(
        lambda arr: float(Tensor(arr).layernorm(Tensor(gamma.data), Tensor(beta.data)).data.sum()), x.copy()
    )
    np.testing.assert_allclose(t.grad, expected, rtol=1e-4, atol=1e-6)


def test_transpose_reshape_grad():
    check(lambda t: t.reshape(2, 6).transpose((1, 0)), rng.normal(size=(3, 4)))


def test_embedding_grad():
    w = Tensor(rng.normal(size=(6, 3)), requires_grad=True)
    idx = np.array([[0, 2], [2, 5]])
    embedding(w, idx).sum().backward()
    assert w.grad[2].tolist() == [2.0, 2.0, 2.0]
    assert w.grad[1].tolist() == [0.0, 0.0, 0.0]


def test_cross_entropy_grad():
    targets = np.array([0, 2, 1])
    x = rng.normal(size=(3, 4))
    t = Tensor(x.copy(), requires_grad=True)
    cross_entropy(t, targets).backward()
    expected = numeric_grad(lambda arr: float(cross_entropy(Tensor(arr), targets).data), x.copy())
    np.testing.assert_allclose(t.grad, expected, rtol=1e-4, atol=1e-6)


def test_cross_entropy_perfect_prediction_near_zero():
    logits = Tensor(np.array([[20.0, -20.0], [-20.0, 20.0]]))
    assert float(cross_entropy(logits, np.array([0, 1])).data) < 1e-6


def test_backward_accumulates_shared_node():
    t = Tensor(np.array([2.0]), requires_grad=True)
    y = t * t + t
    y.backward()
    assert t.grad[0] == pytest.approx(5.0)
