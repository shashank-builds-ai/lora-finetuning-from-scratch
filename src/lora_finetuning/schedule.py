"""Learning-rate schedules, as small inspectable objects.

Steps are 1-indexed everywhere (step 1 is the first optimizer step),
matching :func:`lora_finetuning.train.train_steps`.

The default schedule, :class:`WarmupCosineSchedule`, is the one the
training loop originally hard-coded: linear warmup over the first 5%
of steps, then cosine decay to 10% of the base learning rate. It is
now configurable (warmup length, floor) and replaceable — pass any
object with an ``lr_at(step)`` method to ``train_steps(schedule=...)``,
or one of the names ``"warmup_cosine"`` (default), ``"cosine"``
(no warmup), or ``"constant"``.
"""

from __future__ import annotations

import math
from typing import Protocol, runtime_checkable


@runtime_checkable
class LearningRateSchedule(Protocol):
    """Anything that can answer "what lr at this 1-indexed step?"."""

    def lr_at(self, step: int) -> float:
        ...


def _check_step(step: int) -> None:
    if step < 1:
        raise ValueError(f"step is 1-indexed, got {step}")


def _check_base_lr(base_lr: float) -> None:
    # NaN slips past a plain ``base_lr <= 0`` check (every comparison
    # with NaN is False) and inf passes it, so check finiteness too —
    # either would silently poison every optimizer step.
    if not math.isfinite(base_lr) or base_lr <= 0:
        raise ValueError("base_lr must be positive and finite")


class ConstantSchedule:
    """The same learning rate at every step (no warmup, no decay)."""

    def __init__(self, base_lr: float) -> None:
        _check_base_lr(base_lr)
        self.base_lr = float(base_lr)

    def lr_at(self, step: int) -> float:
        _check_step(step)
        return self.base_lr


class WarmupCosineSchedule:
    """Linear warmup, then cosine decay to ``min_lr_ratio * base_lr``.

    - Steps ``1..warmup_steps``: lr ramps linearly, reaching
      ``base_lr`` exactly at ``step == warmup_steps`` (step 1 gets
      ``base_lr / warmup_steps``, not 0, so the first update counts).
    - Later steps: cosine decay from ``base_lr`` toward the floor,
      reaching it at ``step == total_steps`` and staying there for
      any step beyond (the cosine is clamped, never rises again).

    ``warmup_steps`` defaults to ``max(1, total_steps // 20)`` — 5%
    of the run, the training loop's original behaviour. Pass
    ``warmup_steps=0`` for pure cosine decay, or ``warmup_ratio`` to
    size the warmup as a fraction of ``total_steps``.
    """

    def __init__(
        self,
        base_lr: float,
        total_steps: int,
        warmup_steps: int | None = None,
        warmup_ratio: float | None = None,
        min_lr_ratio: float = 0.1,
    ) -> None:
        _check_base_lr(base_lr)
        if total_steps < 1:
            raise ValueError("total_steps must be at least 1")
        if warmup_steps is not None and warmup_ratio is not None:
            raise ValueError("pass warmup_steps or warmup_ratio, not both")
        if warmup_ratio is not None:
            if not 0.0 <= warmup_ratio < 1.0:
                raise ValueError("warmup_ratio must be in [0, 1)")
            warmup_steps = int(total_steps * warmup_ratio)
        if warmup_steps is None:
            warmup_steps = max(1, total_steps // 20)
        if warmup_steps < 0:
            raise ValueError("warmup_steps must be at least 0")
        if not 0.0 <= min_lr_ratio <= 1.0:
            raise ValueError("min_lr_ratio must be in [0, 1]")
        self.base_lr = float(base_lr)
        self.total_steps = int(total_steps)
        self.warmup_steps = int(warmup_steps)
        self.min_lr_ratio = float(min_lr_ratio)

    @property
    def min_lr(self) -> float:
        return self.base_lr * self.min_lr_ratio

    def lr_at(self, step: int) -> float:
        _check_step(step)
        if step <= self.warmup_steps:
            return self.base_lr * step / self.warmup_steps
        progress = (step - self.warmup_steps) / max(1, self.total_steps - self.warmup_steps)
        progress = min(1.0, progress)
        return self.base_lr * (
            self.min_lr_ratio
            + (1.0 - self.min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))
        )


def make_schedule(
    name: str,
    base_lr: float,
    total_steps: int,
    warmup_steps: int | None = None,
    warmup_ratio: float | None = None,
    min_lr_ratio: float = 0.1,
) -> LearningRateSchedule:
    """Build a schedule by name: warmup_cosine | cosine | constant."""
    if name == "warmup_cosine":
        return WarmupCosineSchedule(
            base_lr, total_steps,
            warmup_steps=warmup_steps, warmup_ratio=warmup_ratio,
            min_lr_ratio=min_lr_ratio,
        )
    if name == "cosine":
        if warmup_steps not in (None, 0) or warmup_ratio not in (None, 0.0):
            raise ValueError("'cosine' has no warmup; use 'warmup_cosine'")
        return WarmupCosineSchedule(
            base_lr, total_steps, warmup_steps=0, min_lr_ratio=min_lr_ratio
        )
    if name == "constant":
        if warmup_steps is not None or warmup_ratio is not None:
            raise ValueError("'constant' takes no warmup options")
        return ConstantSchedule(base_lr)
    raise ValueError(
        f"unknown schedule {name!r}; choose 'warmup_cosine', 'cosine', or 'constant'"
    )
