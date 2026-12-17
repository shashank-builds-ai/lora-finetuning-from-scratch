import numpy as np
import pytest

from lora_finetuning import CharTokenizer, LoRAConfig, ModelConfig, TinyTransformer
from lora_finetuning.cli import load_corpora
from lora_finetuning.train import batch_loss, evaluate_loss, train_steps

TEXT = "the quick brown fox jumps over the lazy dog. " * 20


def small_model(seed=3):
    tok = CharTokenizer(TEXT)
    model = TinyTransformer(
        ModelConfig(vocab_size=tok.vocab_size, d_model=16, n_head=2, n_layer=2, d_ff=32, context=16),
        seed=seed,
    )
    return tok, model


def test_lora_noop_at_init():
    _, model = small_model()
    ids = np.arange(8)[None, :] % 10
    before = model.forward(ids).data.copy()
    model.add_lora(LoRAConfig(rank=2, alpha=4.0))
    after = model.forward(ids).data
    np.testing.assert_allclose(before, after, atol=1e-7)


def test_lora_only_adapters_trainable():
    _, model = small_model()
    total = model.parameter_count()
    adapted = model.add_lora(LoRAConfig(rank=2, alpha=4.0))
    assert len(adapted) == 6  # q, v, mlp.fc in each of 2 blocks
    trainable = model.trainable_parameters()
    assert all("lora" in p.name for p in trainable)
    assert model.parameter_count(trainable_only=True) < total


def test_lora_param_count_formula():
    _, model = small_model()
    model.add_lora(LoRAConfig(rank=2, alpha=4.0))
    # per block: q (2*16+16*2) + v (same) + fc (2*16+32*2) = 64+64+96 = 224; x2 blocks
    assert model.parameter_count(trainable_only=True) == 448


def test_lora_scaling():
    assert LoRAConfig(rank=4, alpha=8.0).scaling == 2.0


def test_lora_rejects_bad_rank_and_duplicate():
    _, model = small_model()
    with pytest.raises(ValueError):
        model.add_lora(LoRAConfig(rank=0))
    _, model = small_model()
    model.add_lora(LoRAConfig(rank=2))
    with pytest.raises(ValueError):
        model.add_lora(LoRAConfig(rank=2))


def test_lora_unknown_targets():
    _, model = small_model()
    with pytest.raises(ValueError):
        model.add_lora(LoRAConfig(rank=2, targets=("nope",)))


def test_merge_unmerge_equivalence_after_training():
    tok, model = small_model()
    model.add_lora(LoRAConfig(rank=2, alpha=4.0))
    train_steps(model, tok.encode(TEXT), steps=15, batch_size=8, lr=1e-2, seed=1)
    ids = np.arange(8)[None, :] % 10
    adapter_out = model.forward(ids).data.copy()
    model.merge_lora()
    merged_out = model.forward(ids).data.copy()
    np.testing.assert_allclose(adapter_out, merged_out, atol=1e-5)
    model.unmerge_lora()
    np.testing.assert_allclose(adapter_out, model.forward(ids).data, atol=1e-5)


def test_frozen_base_unchanged_by_lora_training():
    tok, model = small_model()
    model.add_lora(LoRAConfig(rank=2, alpha=4.0))
    frozen_before = {p.name: p.data.copy() for p in model.parameters() if not p.requires_grad}
    train_steps(model, tok.encode(TEXT), steps=15, batch_size=8, lr=1e-2, seed=1)
    for p in model.parameters():
        if not p.requires_grad:
            np.testing.assert_array_equal(p.data, frozen_before[p.name])


def test_overfit_tiny_batch_loss_decreases():
    tok, model = small_model()
    ids = tok.encode(TEXT)
    x = np.stack([ids[:16], ids[16:32]])
    y = np.stack([ids[1:17], ids[17:33]])
    first = float(batch_loss(model, x, y).data)
    # Train repeatedly on the same tiny batch via a short corpus slice.
    history = train_steps(model, ids[:64], steps=60, batch_size=8, lr=1e-2, seed=2)
    assert history[-1]["loss"] < first


def test_training_deterministic_given_seed():
    tok, a = small_model()
    _, b = small_model()
    ha = train_steps(a, tok.encode(TEXT), steps=10, batch_size=8, lr=1e-2, seed=9)
    hb = train_steps(b, tok.encode(TEXT), steps=10, batch_size=8, lr=1e-2, seed=9)
    assert ha == hb


def test_train_steps_requires_trainable_params():
    tok, model = small_model()
    model.freeze_base()
    with pytest.raises(ValueError):
        train_steps(model, tok.encode(TEXT), steps=1)


def test_corpora_load_and_tokenize():
    base, style = load_corpora()
    assert len(base) > 1000 and len(style) > 1000
    tok = CharTokenizer(base + style)
    assert tok.decode(tok.encode(style[:50])) == style[:50]


def test_lora_reduces_style_loss_short_run():
    base, style = load_corpora()
    tok = CharTokenizer(base + style)
    model = TinyTransformer(ModelConfig(vocab_size=tok.vocab_size), seed=7)
    train_steps(model, tok.encode(base), steps=40, lr=1e-2, seed=7)
    before = evaluate_loss(model, tok.encode(style))
    model.add_lora(LoRAConfig(rank=4, alpha=8.0))
    train_steps(model, tok.encode(style), steps=60, lr=1e-2, seed=8)
    after = evaluate_loss(model, tok.encode(style))
    assert after < before
