"""Tiny transformer + LoRA fine-tuning, implemented from scratch in NumPy."""

from .autodiff import Tensor, cross_entropy, embedding
from .model import LoRAConfig, ModelConfig, TinyTransformer
from .tokenizer import CharTokenizer
from .train import Adam, evaluate_loss, generate, train_steps

__all__ = [
    "Adam",
    "CharTokenizer",
    "LoRAConfig",
    "ModelConfig",
    "Tensor",
    "TinyTransformer",
    "cross_entropy",
    "embedding",
    "evaluate_loss",
    "generate",
    "train_steps",
]
