"""Adapter-only LoRA checkpoints: save/load just the A/B matrices.

The point of LoRA is that one frozen base model can carry many small
task adapters. This module persists *only* the adapter parameters
(plus the rank/alpha/layer metadata needed to re-attach them) to a
single ``.npz`` file, so an adapter trained here can be loaded onto a
fresh copy of the base model and reproduce identical logits -- the
base weights are neither stored nor touched.

Safety properties, all enforced before any mutation:

- Saving a model with no adapters, or with *merged* adapters, is an
  error (a merged adapter saved and re-loaded would double-apply).
- Loading validates the format/version, the model config, the layer
  set, and every array shape/finiteness *before* changing the model,
  so a corrupt or mismatched checkpoint leaves the model untouched.
- Writes are atomic (temp file + rename in the same directory).

Loading mirrors :meth:`TinyTransformer.add_lora` semantics: the base
is frozen and the loaded adapters are the trainable parameters. If
the target model has no adapters yet they are attached; existing
adapters on the same layers have their values replaced. Extra
adapters on layers absent from the checkpoint are an error unless
``strict=False``.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from .autodiff import Tensor
from .model import TinyTransformer

CHECKPOINT_FORMAT = "lora-adapter-checkpoint"
CHECKPOINT_VERSION = 1
_METADATA_KEY = "__metadata__"


class AdapterCheckpointError(ValueError):
    """Raised for missing adapters, merged adapters, or bad checkpoints."""


def _adapted_layers(model: TinyTransformer) -> dict[str, Any]:
    return {
        name: linear
        for name, linear in model.linears().items()
        if linear.has_lora
    }


def adapter_summary(model: TinyTransformer) -> dict[str, Any]:
    """Describe the adapters currently attached to ``model``."""
    layers = []
    total = 0
    for name, linear in sorted(_adapted_layers(model).items()):
        rank = int(linear.lora_a.data.shape[0])
        params = int(linear.lora_a.data.size + linear.lora_b.data.size)
        total += params
        layers.append(
            {
                "name": name,
                "rank": rank,
                "alpha": float(linear.lora_scaling * rank),
                "scaling": float(linear.lora_scaling),
                "merged": bool(linear.merged),
                "parameters": params,
            }
        )
    return {"layers": layers, "layer_count": len(layers), "parameters": total}


def _model_config_dict(model: TinyTransformer) -> dict[str, int]:
    config = model.config
    return {
        "vocab_size": config.vocab_size,
        "d_model": config.d_model,
        "n_head": config.n_head,
        "n_layer": config.n_layer,
        "d_ff": config.d_ff,
        "context": config.context,
    }


def save_adapter(
    model: TinyTransformer,
    path: str | Path,
    *,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write only the LoRA A/B matrices to ``path`` (atomically).

    Returns a summary dict (layers, parameter count, file size).
    Raises :class:`AdapterCheckpointError` if the model has no
    adapters or any adapter is merged, and ``ValueError`` if
    ``metadata`` is not JSON-serializable.
    """
    adapted = _adapted_layers(model)
    if not adapted:
        raise AdapterCheckpointError(
            "model has no LoRA adapters to save; call add_lora first"
        )
    merged = [name for name, linear in adapted.items() if linear.merged]
    if merged:
        raise AdapterCheckpointError(
            f"adapters are merged into the base weights ({', '.join(sorted(merged))}); "
            "call unmerge_lora() before saving, or the update would double-apply on load"
        )
    if metadata is not None:
        try:
            json.dumps(metadata)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"metadata must be JSON-serializable: {exc}") from exc

    summary = adapter_summary(model)
    header = {
        "format": CHECKPOINT_FORMAT,
        "version": CHECKPOINT_VERSION,
        "model_config": _model_config_dict(model),
        "layers": [
            {
                "name": layer["name"],
                "rank": layer["rank"],
                "alpha": layer["alpha"],
                "scaling": layer["scaling"],
                "a_shape": list(adapted[layer["name"]].lora_a.data.shape),
                "b_shape": list(adapted[layer["name"]].lora_b.data.shape),
            }
            for layer in summary["layers"]
        ],
        "parameters": summary["parameters"],
        "metadata": metadata or {},
    }
    arrays: dict[str, np.ndarray] = {
        _METADATA_KEY: np.array(json.dumps(header, sort_keys=True))
    }
    for index, layer in enumerate(header["layers"]):
        linear = adapted[layer["name"]]
        arrays[f"layer{index}.lora_a"] = np.asarray(linear.lora_a.data)
        arrays[f"layer{index}.lora_b"] = np.asarray(linear.lora_b.data)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, suffix=".tmp.npz")
    try:
        with os.fdopen(fd, "wb") as handle:
            np.savez_compressed(handle, **arrays)
        os.replace(tmp_name, path)
    except BaseException:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return {
        "path": str(path),
        "layers": [layer["name"] for layer in header["layers"]],
        "layer_count": len(header["layers"]),
        "parameters": summary["parameters"],
        "bytes": path.stat().st_size,
    }


def _read_checkpoint(path: Path) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    if not path.exists():
        raise FileNotFoundError(f"adapter checkpoint not found: {path}")
    try:
        with np.load(path, allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in archive.files}
    except Exception as exc:
        raise AdapterCheckpointError(f"cannot read checkpoint {path}: {exc}") from exc
    if _METADATA_KEY not in arrays:
        raise AdapterCheckpointError(
            f"{path} is not a {CHECKPOINT_FORMAT} file (no metadata header)"
        )
    try:
        header = json.loads(str(arrays[_METADATA_KEY]))
    except (ValueError, TypeError) as exc:
        raise AdapterCheckpointError(f"corrupt checkpoint header in {path}: {exc}") from exc
    if not isinstance(header, dict) or header.get("format") != CHECKPOINT_FORMAT:
        raise AdapterCheckpointError(
            f"{path} is not a {CHECKPOINT_FORMAT} file "
            f"(format={header.get('format')!r})" if isinstance(header, dict)
            else f"{path} is not a {CHECKPOINT_FORMAT} file"
        )
    if header.get("version") != CHECKPOINT_VERSION:
        raise AdapterCheckpointError(
            f"unsupported checkpoint version {header.get('version')!r}; "
            f"expected {CHECKPOINT_VERSION}"
        )
    return header, arrays


def load_adapter(
    model: TinyTransformer,
    path: str | Path,
    *,
    strict: bool = True,
) -> dict[str, Any]:
    """Attach/replace adapters on ``model`` from a checkpoint file.

    Validates everything before mutating the model. On success the
    base is frozen and the loaded adapters are trainable (mirroring
    ``add_lora``). Returns the checkpoint header summary including
    any user ``metadata`` stored at save time.
    """
    path = Path(path)
    header, arrays = _read_checkpoint(path)

    expected_config = header.get("model_config") or {}
    actual_config = _model_config_dict(model)
    mismatched = {
        key: (expected_config.get(key), actual_config.get(key))
        for key in actual_config
        if expected_config.get(key) != actual_config.get(key)
    }
    if mismatched:
        raise AdapterCheckpointError(
            f"model config mismatch (checkpoint, model): {mismatched}"
        )

    layers = header.get("layers")
    if not isinstance(layers, list) or not layers:
        raise AdapterCheckpointError("checkpoint contains no adapter layers")
    linears = model.linears()
    names = [layer.get("name") for layer in layers if isinstance(layer, dict)]
    if len(names) != len(layers) or len(set(names)) != len(names):
        raise AdapterCheckpointError("checkpoint layer list is malformed or duplicated")
    unknown = [name for name in names if name not in linears]
    if unknown:
        raise AdapterCheckpointError(f"checkpoint targets unknown layers: {unknown}")
    if strict:
        extra = sorted(set(_adapted_layers(model)) - set(names))
        if extra:
            raise AdapterCheckpointError(
                f"model has adapters on layers absent from the checkpoint: {extra} "
                "(pass strict=False to leave them in place)"
            )
    merged_targets = [name for name in names if linears[name].merged]
    if merged_targets:
        raise AdapterCheckpointError(
            f"target layers have merged adapters ({', '.join(sorted(merged_targets))}); "
            "call unmerge_lora() before loading"
        )

    # Validate every array before touching the model.
    staged: list[tuple[str, np.ndarray, np.ndarray, float]] = []
    for index, layer in enumerate(layers):
        name = layer["name"]
        linear = linears[name]
        rank = layer.get("rank")
        a_key, b_key = f"layer{index}.lora_a", f"layer{index}.lora_b"
        if a_key not in arrays or b_key not in arrays:
            raise AdapterCheckpointError(f"checkpoint is missing arrays for {name}")
        a, b = arrays[a_key], arrays[b_key]
        expected_a = (rank, linear.in_features)
        expected_b = (linear.out_features, rank)
        if tuple(a.shape) != expected_a or tuple(b.shape) != expected_b:
            raise AdapterCheckpointError(
                f"shape mismatch for {name}: checkpoint A{tuple(a.shape)}/"
                f"B{tuple(b.shape)}, expected A{expected_a}/B{expected_b}"
            )
        if list(a.shape) != layer.get("a_shape") or list(b.shape) != layer.get("b_shape"):
            raise AdapterCheckpointError(f"header shapes disagree with arrays for {name}")
        if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
            raise AdapterCheckpointError(f"non-finite adapter values for {name}")
        scaling = layer.get("scaling")
        if not isinstance(scaling, (int, float)) or isinstance(scaling, bool):
            raise AdapterCheckpointError(f"missing scaling for {name}")
        staged.append((name, a.astype(np.float32), b.astype(np.float32), float(scaling)))

    model.freeze_base()
    for name, a, b, scaling in staged:
        linear = linears[name]
        if linear.has_lora:
            linear.lora_a.data = a.copy()
            linear.lora_b.data = b.copy()
            linear.lora_a.requires_grad = True
            linear.lora_b.requires_grad = True
        else:
            linear.lora_a = Tensor(a.copy(), requires_grad=True, name=name + ".lora_a")
            linear.lora_b = Tensor(b.copy(), requires_grad=True, name=name + ".lora_b")
        linear.lora_scaling = scaling
        linear.merged = False
    return {
        "path": str(path),
        "layers": names,
        "layer_count": len(names),
        "parameters": int(sum(a.size + b.size for _, a, b, _ in staged)),
        "metadata": header.get("metadata") or {},
    }
