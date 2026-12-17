"""A tiny reverse-mode autodiff engine over NumPy arrays.

Written from scratch for this project. It supports exactly the operations the
transformer needs: broadcast add/mul, matmul, transpose, reshape, softmax,
layer norm, GELU, embedding lookup, and cross-entropy. Every operation is
gradient-checked against finite differences in the test suite.
"""

from __future__ import annotations

import numpy as np


def _reduce_grad(grad: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Sum a broadcast gradient back down to ``shape``."""
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    for axis, dim in enumerate(shape):
        if dim == 1 and grad.shape[axis] != 1:
            grad = grad.sum(axis=axis, keepdims=True)
    return grad.reshape(shape)


class Tensor:
    """An ndarray plus gradient bookkeeping for reverse-mode autodiff."""

    def __init__(self, data, _parents=(), _backward=None, requires_grad=False, name=""):
        arr = np.asarray(data)
        self.data = arr if arr.dtype.kind == "f" else arr.astype(np.float64)
        self.grad = np.zeros_like(self.data)
        self.requires_grad = requires_grad
        self.name = name
        self._parents = tuple(_parents)
        self._backward = _backward or (lambda: None)

    @property
    def shape(self):
        return self.data.shape

    def zero_grad(self):
        self.grad = np.zeros_like(self.data)

    def backward(self):
        topo, seen = [], set()

        def visit(node):
            if id(node) in seen:
                return
            seen.add(id(node))
            for parent in node._parents:
                visit(parent)
            topo.append(node)

        visit(self)
        self.grad = np.ones_like(self.data)
        for node in reversed(topo):
            node._backward()

    # -- elementwise -----------------------------------------------------
    def __add__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other)
        out = Tensor(self.data + other.data, (self, other))

        def _backward():
            self.grad += _reduce_grad(out.grad, self.data.shape)
            other.grad += _reduce_grad(out.grad, other.data.shape)

        out._backward = _backward
        return out

    __radd__ = __add__

    def __mul__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other)
        out = Tensor(self.data * other.data, (self, other))

        def _backward():
            self.grad += _reduce_grad(out.grad * other.data, self.data.shape)
            other.grad += _reduce_grad(out.grad * self.data, other.data.shape)

        out._backward = _backward
        return out

    __rmul__ = __mul__

    def __neg__(self):
        return self * -1.0

    def __sub__(self, other):
        return self + (-other if isinstance(other, Tensor) else -float(other))

    # -- linear algebra --------------------------------------------------
    def matmul(self, other: "Tensor") -> "Tensor":
        out = Tensor(np.matmul(self.data, other.data), (self, other))

        def _backward():
            grad_a = np.matmul(out.grad, np.swapaxes(other.data, -1, -2))
            grad_b = np.matmul(np.swapaxes(self.data, -1, -2), out.grad)
            self.grad += _reduce_grad(grad_a, self.data.shape)
            other.grad += _reduce_grad(grad_b, other.data.shape)

        out._backward = _backward
        return out

    __matmul__ = matmul

    def transpose(self, axes=None) -> "Tensor":
        if axes is None:
            axes = tuple(reversed(range(self.data.ndim)))
        inverse = tuple(np.argsort(axes))
        out = Tensor(np.transpose(self.data, axes), (self,))

        def _backward():
            self.grad += np.transpose(out.grad, inverse)

        out._backward = _backward
        return out

    @property
    def T(self) -> "Tensor":
        return self.transpose()

    def reshape(self, *shape) -> "Tensor":
        out = Tensor(self.data.reshape(shape), (self,))

        def _backward():
            self.grad += out.grad.reshape(self.data.shape)

        out._backward = _backward
        return out

    def sum(self) -> "Tensor":
        out = Tensor(np.array(self.data.sum()), (self,))

        def _backward():
            self.grad += np.ones_like(self.data) * out.grad

        out._backward = _backward
        return out

    # -- nonlinearities --------------------------------------------------
    def softmax(self) -> "Tensor":
        shifted = self.data - self.data.max(axis=-1, keepdims=True)
        exp = np.exp(shifted)
        probs = exp / exp.sum(axis=-1, keepdims=True)
        out = Tensor(probs, (self,))

        def _backward():
            dot = np.sum(out.grad * probs, axis=-1, keepdims=True)
            self.grad += probs * (out.grad - dot)

        out._backward = _backward
        return out

    def gelu(self) -> "Tensor":
        x = self.data
        c = np.sqrt(2.0 / np.pi)
        inner = c * (x + 0.044715 * x**3)
        tanh = np.tanh(inner)
        out = Tensor(0.5 * x * (1.0 + tanh), (self,))

        def _backward():
            d_inner = c * (1.0 + 3.0 * 0.044715 * x**2)
            deriv = 0.5 * (1.0 + tanh) + 0.5 * x * (1.0 - tanh**2) * d_inner
            self.grad += out.grad * deriv

        out._backward = _backward
        return out

    def layernorm(self, gamma: "Tensor", beta: "Tensor", eps: float = 1e-5) -> "Tensor":
        x = self.data
        mean = x.mean(axis=-1, keepdims=True)
        var = x.var(axis=-1, keepdims=True)
        std_inv = 1.0 / np.sqrt(var + eps)
        x_hat = (x - mean) * std_inv
        out = Tensor(x_hat * gamma.data + beta.data, (self, gamma, beta))

        def _backward():
            n = x.shape[-1]
            d_x_hat = out.grad * gamma.data
            gamma.grad += _reduce_grad(out.grad * x_hat, gamma.data.shape)
            beta.grad += _reduce_grad(out.grad, beta.data.shape)
            d_var = np.sum(d_x_hat * (x - mean) * -0.5 * std_inv**3, axis=-1, keepdims=True)
            d_mean = (
                np.sum(d_x_hat * -std_inv, axis=-1, keepdims=True)
                + d_var * np.mean(-2.0 * (x - mean), axis=-1, keepdims=True)
            )
            self.grad += d_x_hat * std_inv + d_var * 2.0 * (x - mean) / n + d_mean / n

        out._backward = _backward
        return out


def embedding(weight: Tensor, indices: np.ndarray) -> Tensor:
    """Gather rows of ``weight`` by integer ``indices`` (any shape)."""
    out = Tensor(weight.data[indices], (weight,))

    def _backward():
        np.add.at(weight.grad, indices, out.grad)

    out._backward = _backward
    return out


def cross_entropy(logits: Tensor, targets: np.ndarray) -> Tensor:
    """Mean cross-entropy for 2-D logits ``(n, vocab)`` and targets ``(n,)``."""
    data = logits.data
    shifted = data - data.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    probs = exp / exp.sum(axis=-1, keepdims=True)
    n = data.shape[0]
    picked = np.maximum(probs[np.arange(n), targets], 1e-12)
    out = Tensor(np.array(-np.log(picked).mean()), (logits,))

    def _backward():
        grad = probs.copy()
        grad[np.arange(n), targets] -= 1.0
        logits.grad += grad / n * out.grad

    out._backward = _backward
    return out
