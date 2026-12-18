"""Tiny transformer + LoRA fine-tuning, implemented from scratch in NumPy."""

from .autodiff import Tensor, cross_entropy, embedding
from .model import LoRAConfig, ModelConfig, TinyTransformer
from .schedule import ConstantSchedule, LearningRateSchedule, WarmupCosineSchedule, make_schedule
from .tokenizer import CharTokenizer
from .train import Adam, clip_grad_norm, evaluate_loss, generate, train_steps

__all__ = [
    "Adam",
    "ConstantSchedule",
    "LearningRateSchedule",
    "WarmupCosineSchedule",
    "CharTokenizer",
    "LoRAConfig",
    "ModelConfig",
    "Tensor",
    "TinyTransformer",
    "clip_grad_norm",
    "cross_entropy",
    "embedding",
    "evaluate_loss",
    "generate",
    "make_schedule",
    "train_steps",
]
