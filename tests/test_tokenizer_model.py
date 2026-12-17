import numpy as np
import pytest

from lora_finetuning import CharTokenizer, ModelConfig, TinyTransformer, generate


def test_tokenizer_roundtrip():
    tok = CharTokenizer("hello world\n")
    assert tok.decode(tok.encode("hello")) == "hello"
    assert tok.vocab_size == len(set("hello world\n"))


def test_tokenizer_rejects_unknown():
    tok = CharTokenizer("abc")
    with pytest.raises(ValueError):
        tok.encode("abcd")


def test_tokenizer_empty_text():
    with pytest.raises(ValueError):
        CharTokenizer("")


def small_model(vocab=20, seed=3):
    return TinyTransformer(ModelConfig(vocab_size=vocab, d_model=16, n_head=2, n_layer=2, d_ff=32, context=12), seed=seed)


def test_forward_shape():
    model = small_model()
    logits = model.forward(np.zeros((2, 7), dtype=np.int64))
    assert logits.shape == (2, 7, 20)


def test_forward_rejects_long_sequence():
    model = small_model()
    with pytest.raises(ValueError):
        model.forward(np.zeros((1, 13), dtype=np.int64))


def test_causal_mask_future_does_not_change_past():
    model = small_model()
    a = np.array([[1, 2, 3, 4, 5]])
    b = np.array([[1, 2, 3, 9, 9]])
    la = model.forward(a).data[0, :3]
    lb = model.forward(b).data[0, :3]
    np.testing.assert_allclose(la, lb, atol=1e-6)


def test_seeded_init_deterministic():
    a, b = small_model(seed=5), small_model(seed=5)
    np.testing.assert_array_equal(a.tok_emb.data, b.tok_emb.data)
    c = small_model(seed=6)
    assert not np.array_equal(a.tok_emb.data, c.tok_emb.data)


def test_parameter_count_positive_and_trainable_matches_total():
    model = small_model()
    assert model.parameter_count() > 0
    assert model.parameter_count(trainable_only=True) == model.parameter_count()


def test_config_head_divisibility():
    with pytest.raises(ValueError):
        ModelConfig(vocab_size=10, d_model=15, n_head=2)


def test_generate_length_and_determinism():
    model = small_model()
    prompt = np.array([1, 2, 3])
    out1 = generate(model, prompt, max_new_tokens=10, temperature=0.8, seed=1)
    out2 = generate(model, prompt, max_new_tokens=10, temperature=0.8, seed=1)
    assert len(out1) == 13
    np.testing.assert_array_equal(out1, out2)
    assert out1[:3].tolist() == [1, 2, 3]


def test_generate_greedy():
    model = small_model()
    out = generate(model, np.array([1]), max_new_tokens=5, temperature=0.0)
    assert len(out) == 6
    assert np.all(out < 20)
