"""Adam optimizer, batching, training loop, evaluation, and generation."""

from __future__ import annotations

import numpy as np

from .autodiff import Tensor, cross_entropy
from .model import TinyTransformer


class Adam:
    def __init__(self, params: list[Tensor], lr: float = 3e-3, betas=(0.9, 0.999), eps: float = 1e-8):
        self.params = params
        self.lr = lr
        self.betas = betas
        self.eps = eps
        self.t = 0
        self.m = [np.zeros_like(p.data) for p in params]
        self.v = [np.zeros_like(p.data) for p in params]

    def step(self, lr: float | None = None):
        self.t += 1
        rate = self.lr if lr is None else lr
        b1, b2 = self.betas
        for i, p in enumerate(self.params):
            self.m[i] = b1 * self.m[i] + (1 - b1) * p.grad
            self.v[i] = b2 * self.v[i] + (1 - b2) * p.grad**2
            m_hat = self.m[i] / (1 - b1**self.t)
            v_hat = self.v[i] / (1 - b2**self.t)
            p.data = (p.data - rate * m_hat / (np.sqrt(v_hat) + self.eps)).astype(p.data.dtype)


def get_batch(ids: np.ndarray, batch_size: int, context: int, rng: np.random.Generator):
    starts = rng.integers(0, len(ids) - context - 1, size=batch_size)
    x = np.stack([ids[s : s + context] for s in starts])
    y = np.stack([ids[s + 1 : s + context + 1] for s in starts])
    return x, y


def batch_loss(model: TinyTransformer, x: np.ndarray, y: np.ndarray) -> Tensor:
    logits = model.forward(x)
    return cross_entropy(logits.reshape(-1, model.config.vocab_size), y.reshape(-1))


def evaluate_loss(model: TinyTransformer, ids: np.ndarray, batches: int = 8, batch_size: int = 16, seed: int = 123) -> float:
    """Average loss over fixed-seed random windows (deterministic given seed)."""
    rng = np.random.default_rng(seed)
    losses = []
    for _ in range(batches):
        x, y = get_batch(ids, batch_size, model.config.context, rng)
        losses.append(float(batch_loss(model, x, y).data))
    return float(np.mean(losses))


def clip_grad_norm(params: list[Tensor], max_norm: float = 1.0) -> float:
    total = float(np.sqrt(sum(np.sum(p.grad**2) for p in params)))
    if total > max_norm:
        scale = max_norm / total
        for p in params:
            p.grad = p.grad * scale
    return total


def train_steps(
    model: TinyTransformer,
    ids: np.ndarray,
    steps: int,
    batch_size: int = 16,
    lr: float = 5e-3,
    seed: int = 7,
    log_every: int = 50,
) -> list[dict]:
    """Train only the currently-trainable parameters; return loss history."""
    params = model.trainable_parameters()
    if not params:
        raise ValueError("no trainable parameters")
    optimizer = Adam(params, lr=lr)
    rng = np.random.default_rng(seed)
    history = []
    for step in range(1, steps + 1):
        # Linear warmup for 5% of steps, then cosine decay to 10% of lr.
        warmup = max(1, steps // 20)
        if step <= warmup:
            rate = lr * step / warmup
        else:
            progress = (step - warmup) / max(1, steps - warmup)
            rate = lr * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * progress)))
        x, y = get_batch(ids, batch_size, model.config.context, rng)
        model.zero_grad()
        loss = batch_loss(model, x, y)
        loss.backward()
        clip_grad_norm(params, 1.0)
        optimizer.step(lr=float(rate))
        if step == 1 or step % log_every == 0 or step == steps:
            history.append({"step": step, "loss": float(loss.data)})
    return history


def generate(
    model: TinyTransformer,
    prompt_ids: np.ndarray,
    max_new_tokens: int = 120,
    temperature: float = 0.8,
    seed: int = 7,
) -> np.ndarray:
    """Sample continuation ids (prompt included) with a seeded RNG."""
    rng = np.random.default_rng(seed)
    ids = list(prompt_ids)
    for _ in range(max_new_tokens):
        window = np.array([ids[-model.config.context :]])
        logits = model.forward(window).data[0, -1]
        if temperature <= 0:
            nxt = int(np.argmax(logits))
        else:
            scaled = logits / temperature
            probs = np.exp(scaled - scaled.max())
            probs /= probs.sum()
            nxt = int(rng.choice(len(probs), p=probs))
        ids.append(nxt)
    return np.array(ids, dtype=np.int64)
