import math

import numpy as np
import pytest

from lora_finetuning import (
    CharTokenizer,
    ConstantSchedule,
    ModelConfig,
    Tensor,
    TinyTransformer,
    WarmupCosineSchedule,
    clip_grad_norm,
    make_schedule,
    train_steps,
)

TEXT = "the quick brown fox jumps over the lazy dog. " * 20


def small_model(seed=3):
    tok = CharTokenizer(TEXT)
    model = TinyTransformer(
        ModelConfig(vocab_size=tok.vocab_size, d_model=16, n_head=2,
                    n_layer=2, d_ff=32, context=16),
        seed=seed,
    )
    return tok, model


def test_default_schedule_matches_legacy_hardcoded_formula():
    # The training loop originally hard-coded: 5% linear warmup, then
    # cosine decay to 10% of lr. Defaults must reproduce it exactly.
    for steps in (10, 60, 200, 300):
        lr = 1e-2
        warmup = max(1, steps // 20)
        schedule = WarmupCosineSchedule(lr, steps)
        assert schedule.warmup_steps == warmup
        for step in range(1, steps + 1):
            if step <= warmup:
                legacy = lr * step / warmup
            else:
                progress = (step - warmup) / max(1, steps - warmup)
                legacy = lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))
            assert schedule.lr_at(step) == pytest.approx(legacy, rel=1e-12)


def test_warmup_ramp_peak_and_cosine_floor():
    schedule = WarmupCosineSchedule(0.1, total_steps=100, warmup_steps=10)
    assert schedule.lr_at(1) == pytest.approx(0.01)
    assert schedule.lr_at(5) == pytest.approx(0.05)
    assert schedule.lr_at(10) == pytest.approx(0.1)  # peak at warmup end
    assert schedule.lr_at(55) == pytest.approx(0.055)  # cosine midpoint
    assert schedule.lr_at(100) == pytest.approx(0.01)  # 10% floor
    assert schedule.min_lr == pytest.approx(0.01)


def test_lr_stays_at_floor_beyond_total_steps():
    schedule = WarmupCosineSchedule(0.1, total_steps=50, warmup_steps=5)
    assert schedule.lr_at(51) == pytest.approx(schedule.lr_at(50))
    assert schedule.lr_at(500) == pytest.approx(0.01)


def test_warmup_ratio_and_zero_warmup_cosine():
    assert WarmupCosineSchedule(0.1, 200, warmup_ratio=0.1).warmup_steps == 20
    cosine = make_schedule("cosine", 0.1, 100)
    assert cosine.warmup_steps == 0
    assert cosine.lr_at(100) == pytest.approx(0.01)
    assert cosine.lr_at(1) < 0.1  # already decaying, no ramp
    rates = [cosine.lr_at(step) for step in range(1, 101)]
    assert rates == sorted(rates, reverse=True)  # monotone decay


def test_min_lr_ratio_zero_decays_to_zero():
    schedule = WarmupCosineSchedule(0.1, 100, warmup_steps=10, min_lr_ratio=0.0)
    assert schedule.lr_at(100) == pytest.approx(0.0, abs=1e-12)


def test_schedule_validation():
    with pytest.raises(ValueError):
        WarmupCosineSchedule(0.0, 100)
    for bad_lr in (math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError, match="positive and finite"):
            WarmupCosineSchedule(bad_lr, 100)
        with pytest.raises(ValueError, match="positive and finite"):
            make_schedule("warmup_cosine", bad_lr, 100)
    with pytest.raises(ValueError):
        WarmupCosineSchedule(0.1, 0)
    with pytest.raises(ValueError):
        WarmupCosineSchedule(0.1, 100, warmup_steps=5, warmup_ratio=0.1)
    with pytest.raises(ValueError):
        WarmupCosineSchedule(0.1, 100, warmup_ratio=1.0)
    with pytest.raises(ValueError):
        WarmupCosineSchedule(0.1, 100, min_lr_ratio=1.5)
    with pytest.raises(ValueError):
        WarmupCosineSchedule(0.1, 100).lr_at(0)  # steps are 1-indexed
    with pytest.raises(ValueError):
        make_schedule("exponential", 0.1, 100)
    with pytest.raises(ValueError):
        make_schedule("constant", 0.1, 100, warmup_steps=5)


def test_constant_schedule():
    schedule = ConstantSchedule(3e-3)
    assert [schedule.lr_at(step) for step in (1, 2, 100)] == [3e-3, 3e-3, 3e-3]
    with pytest.raises(ValueError):
        ConstantSchedule(-1.0)
    for bad_lr in (math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError, match="positive and finite"):
            ConstantSchedule(bad_lr)
        with pytest.raises(ValueError, match="positive and finite"):
            make_schedule("constant", bad_lr, 100)


def test_clip_grad_norm_scales_to_cap_and_reports_preclip():
    a, b = Tensor([0.0, 0.0]), Tensor([0.0])
    a.grad = np.array([3.0, 4.0])
    b.grad = np.array([0.0])
    total = clip_grad_norm([a, b], max_norm=1.0)
    assert total == pytest.approx(5.0)
    assert np.linalg.norm(a.grad) == pytest.approx(1.0)
    # Direction preserved.
    assert a.grad[0] / a.grad[1] == pytest.approx(3.0 / 4.0)


def test_clip_grad_norm_noop_under_cap_and_validation():
    a = Tensor([0.0, 0.0])
    a.grad = np.array([0.3, 0.4])
    assert clip_grad_norm([a], max_norm=1.0) == pytest.approx(0.5)
    np.testing.assert_array_equal(a.grad, [0.3, 0.4])
    with pytest.raises(ValueError):
        clip_grad_norm([a], max_norm=0.0)


def test_train_steps_history_records_lr_and_grad_norm():
    tok, model = small_model()
    history = train_steps(model, tok.encode(TEXT), steps=20, batch_size=8,
                          lr=1e-2, seed=1, log_every=10)
    assert [h["step"] for h in history] == [1, 10, 20]
    # Default warmup is max(1, 20 // 20) = 1 step: step 1 at full lr,
    # final step at the 10% floor.
    assert history[0]["lr"] == pytest.approx(1e-2)
    assert history[-1]["lr"] == pytest.approx(1e-3)
    assert all(h["grad_norm"] > 0 for h in history)
    assert all(np.isfinite(h["loss"]) for h in history)


def test_train_steps_constant_schedule_and_no_clipping():
    tok, model = small_model()
    history = train_steps(model, tok.encode(TEXT), steps=10, batch_size=8,
                          lr=5e-3, seed=1, log_every=1,
                          schedule="constant", max_grad_norm=None)
    assert all(h["lr"] == pytest.approx(5e-3) for h in history)
    assert all(h["grad_norm"] > 0 for h in history)


def test_train_steps_custom_schedule_object_and_options():
    tok, model = small_model()
    schedule = WarmupCosineSchedule(2e-2, total_steps=10, warmup_steps=5,
                                    min_lr_ratio=0.5)
    history = train_steps(model, tok.encode(TEXT), steps=10, batch_size=8,
                          seed=1, log_every=1, schedule=schedule,
                          max_grad_norm=0.5)
    assert history[0]["lr"] == pytest.approx(2e-2 / 5)
    assert history[4]["lr"] == pytest.approx(2e-2)
    assert history[-1]["lr"] == pytest.approx(1e-2)
    with pytest.raises(ValueError):
        train_steps(model, tok.encode(TEXT), steps=1, schedule=schedule,
                    warmup_steps=2)
    with pytest.raises(ValueError):
        train_steps(model, tok.encode(TEXT), steps=1, max_grad_norm=0.0)
    with pytest.raises(ValueError):
        train_steps(model, tok.encode(TEXT), steps=1, schedule="nope")
