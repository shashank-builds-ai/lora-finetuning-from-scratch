"""Adapter-only checkpoints: round-trip, validation, atomicity."""

import json

import numpy as np
import pytest

from lora_finetuning import (
    AdapterCheckpointError,
    LoRAConfig,
    ModelConfig,
    TinyTransformer,
    adapter_summary,
    load_adapter,
    save_adapter,
)

CONFIG = ModelConfig(vocab_size=24, d_model=16, n_head=4, n_layer=2, d_ff=32, context=16)
IDS = np.array([[1, 2, 3, 4, 5], [5, 4, 3, 2, 1]])


def make_adapted(seed=7, perturb=True):
    model = TinyTransformer(CONFIG, seed=seed)
    model.add_lora(LoRAConfig(rank=2, alpha=4.0), seed=11)
    if perturb:
        # Stand in for training: move A and B off their init values
        # (B starts at zero, so an unperturbed adapter is a no-op).
        rng = np.random.default_rng(0)
        for linear in model.linears().values():
            if linear.has_lora:
                linear.lora_a.data += rng.normal(0, 0.05, linear.lora_a.data.shape).astype(np.float32)
                linear.lora_b.data += rng.normal(0, 0.05, linear.lora_b.data.shape).astype(np.float32)
    return model


def logits(model):
    return model.forward(IDS).data


def rewrite_checkpoint(path, mutate):
    """Load a checkpoint npz, mutate its arrays/header, write it back."""
    with np.load(path, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    header = json.loads(str(arrays["__metadata__"]))
    mutate(arrays, header)
    arrays["__metadata__"] = np.array(json.dumps(header, sort_keys=True))
    with open(path, "wb") as handle:
        np.savez_compressed(handle, **arrays)


def test_round_trip_onto_fresh_base_reproduces_logits(tmp_path):
    source = make_adapted()
    expected = logits(source)
    path = tmp_path / "nested" / "adapter.npz"  # parent dirs are created
    summary = save_adapter(source, path, metadata={"task": "style-demo"})
    assert summary["layer_count"] == 6
    assert summary["parameters"] == adapter_summary(source)["parameters"]
    assert summary["bytes"] > 0

    fresh = TinyTransformer(CONFIG, seed=7)  # same base, no adapters yet
    assert adapter_summary(fresh)["layer_count"] == 0
    assert not np.allclose(logits(fresh), expected)  # adapter matters

    loaded = load_adapter(fresh, path)
    assert loaded["layers"] == summary["layers"]
    assert loaded["parameters"] == summary["parameters"]
    assert loaded["metadata"] == {"task": "style-demo"}
    np.testing.assert_allclose(logits(fresh), expected, rtol=0, atol=1e-6)
    # Loading mirrors add_lora: base frozen, only adapters trainable.
    trainable = fresh.trainable_parameters()
    assert trainable
    assert all("lora" in p.name for p in trainable)
    assert fresh.parameter_count(trainable_only=True) == summary["parameters"]


def test_checkpoint_contains_only_adapter_arrays(tmp_path):
    source = make_adapted()
    path = tmp_path / "adapter.npz"
    save_adapter(source, path)
    with np.load(path, allow_pickle=False) as archive:
        keys = set(archive.files)
    expected = {"__metadata__"} | {
        f"layer{i}.{kind}" for i in range(6) for kind in ("lora_a", "lora_b")
    }
    assert keys == expected  # no base weights are stored


def test_load_replaces_existing_adapter_values(tmp_path):
    source = make_adapted()
    path = tmp_path / "adapter.npz"
    save_adapter(source, path)

    target = make_adapted(perturb=False)  # zero-B no-op adapters attached
    assert not np.allclose(logits(target), logits(source))
    load_adapter(target, path)
    np.testing.assert_allclose(logits(target), logits(source), rtol=0, atol=1e-6)


def test_save_requires_unmerged_adapters(tmp_path):
    bare = TinyTransformer(CONFIG, seed=7)
    with pytest.raises(AdapterCheckpointError, match="no LoRA adapters"):
        save_adapter(bare, tmp_path / "x.npz")

    merged = make_adapted()
    merged.merge_lora()
    with pytest.raises(AdapterCheckpointError, match="merged"):
        save_adapter(merged, tmp_path / "x.npz")
    merged.unmerge_lora()
    save_adapter(merged, tmp_path / "x.npz")  # works again after unmerge

    with pytest.raises(ValueError, match="JSON-serializable"):
        save_adapter(merged, tmp_path / "y.npz", metadata={"bad": object()})


def test_load_rejects_missing_corrupt_and_wrong_format(tmp_path):
    model = TinyTransformer(CONFIG, seed=7)
    with pytest.raises(FileNotFoundError):
        load_adapter(model, tmp_path / "missing.npz")

    corrupt = tmp_path / "corrupt.npz"
    corrupt.write_bytes(b"this is not a zip archive")
    with pytest.raises(AdapterCheckpointError, match="cannot read"):
        load_adapter(model, corrupt)

    wrong = tmp_path / "wrong.npz"
    with open(wrong, "wb") as handle:
        np.savez_compressed(handle, weights=np.zeros(3))
    with pytest.raises(AdapterCheckpointError, match="not a lora-adapter-checkpoint"):
        load_adapter(model, wrong)
    assert adapter_summary(model)["layer_count"] == 0  # untouched


def test_load_rejects_version_and_config_mismatch(tmp_path):
    source = make_adapted()
    path = tmp_path / "adapter.npz"
    save_adapter(source, path)

    rewrite_checkpoint(path, lambda arrays, header: header.update(version=999))
    with pytest.raises(AdapterCheckpointError, match="unsupported checkpoint version"):
        load_adapter(TinyTransformer(CONFIG, seed=7), path)

    save_adapter(source, path)
    other_config = ModelConfig(
        vocab_size=24, d_model=32, n_head=4, n_layer=2, d_ff=32, context=16
    )
    with pytest.raises(AdapterCheckpointError, match="model config mismatch"):
        load_adapter(TinyTransformer(other_config, seed=7), path)


def test_shape_mismatch_leaves_model_untouched(tmp_path):
    source = make_adapted()
    path = tmp_path / "adapter.npz"
    save_adapter(source, path)

    def break_shape(arrays, header):
        arrays["layer0.lora_a"] = np.zeros((3, 16), dtype=np.float32)  # rank 3 != 2

    rewrite_checkpoint(path, break_shape)
    target = make_adapted(perturb=False)
    before = logits(target).copy()
    with pytest.raises(AdapterCheckpointError, match="shape mismatch"):
        load_adapter(target, path)
    np.testing.assert_array_equal(logits(target), before)


def test_strict_mode_rejects_extra_adapters(tmp_path):
    # Checkpoint covers only attn.q/attn.v/mlp.fc (the defaults)...
    source = make_adapted()
    path = tmp_path / "adapter.npz"
    save_adapter(source, path)

    # ...while the target also adapts attn.k.
    target = TinyTransformer(CONFIG, seed=7)
    target.add_lora(
        LoRAConfig(rank=2, alpha=4.0, targets=("attn.q", "attn.v", "attn.k", "mlp.fc")),
        seed=11,
    )
    with pytest.raises(AdapterCheckpointError, match="absent from the checkpoint"):
        load_adapter(target, path)
    loaded = load_adapter(target, path, strict=False)
    assert loaded["layer_count"] == 6
    # The extra attn.k adapters survive a non-strict load.
    assert adapter_summary(target)["layer_count"] == 8


def test_adapter_summary_reports_rank_alpha_and_merged(tmp_path):
    model = make_adapted()
    summary = adapter_summary(model)
    assert summary["layer_count"] == 6
    # Per block: q/v are 16x16 (rank 2 -> 64 params), mlp.fc is 32x16
    # (rank 2 -> 96 params); two blocks -> 2 * (64 + 64 + 96) = 448.
    assert summary["parameters"] == 448
    assert all(layer["rank"] == 2 for layer in summary["layers"])
    assert all(layer["alpha"] == pytest.approx(4.0) for layer in summary["layers"])
    assert all(layer["merged"] is False for layer in summary["layers"])
    model.merge_lora()
    assert all(layer["merged"] for layer in adapter_summary(model)["layers"])
