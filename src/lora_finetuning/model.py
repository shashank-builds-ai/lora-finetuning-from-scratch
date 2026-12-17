"""A tiny decoder-only transformer with optional LoRA adapters.

Architecture: token + position embeddings, pre-norm blocks with multi-head
causal self-attention and a GELU MLP, final layer norm, linear head.
LoRA (Hu et al., 2021) adds a low-rank update ``(alpha / r) * B @ A`` to
selected linear layers while the base weights stay frozen. ``B`` starts at
zero, so an adapter is an exact no-op at initialization, and adapters can be
merged into (and unmerged from) the base weights with identical outputs.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .autodiff import Tensor, embedding


@dataclass
class ModelConfig:
    vocab_size: int
    d_model: int = 32
    n_head: int = 4
    n_layer: int = 2
    d_ff: int = 64
    context: int = 32

    def __post_init__(self):
        if self.d_model % self.n_head != 0:
            raise ValueError("d_model must be divisible by n_head")


@dataclass
class LoRAConfig:
    rank: int = 4
    alpha: float = 8.0
    targets: tuple[str, ...] = ("attn.q", "attn.v", "mlp.fc")

    @property
    def scaling(self) -> float:
        return self.alpha / self.rank


class Linear:
    """``y = x @ W.T + b`` with an optional LoRA adapter on top."""

    def __init__(self, in_features: int, out_features: int, rng: np.random.Generator, name: str):
        scale = np.sqrt(2.0 / (in_features + out_features))
        self.weight = Tensor(rng.normal(0, scale, (out_features, in_features)).astype(np.float32), requires_grad=True, name=name + ".weight")
        self.bias = Tensor(np.zeros(out_features, dtype=np.float32), requires_grad=True, name=name + ".bias")
        self.name = name
        self.in_features = in_features
        self.out_features = out_features
        self.lora_a: Tensor | None = None
        self.lora_b: Tensor | None = None
        self.lora_scaling = 0.0
        self.merged = False

    def add_lora(self, rank: int, alpha: float, rng: np.random.Generator):
        if self.lora_a is not None:
            raise ValueError(f"{self.name} already has a LoRA adapter")
        if rank <= 0:
            raise ValueError("rank must be positive")
        # A random, B zero: the adapter starts as an exact no-op.
        self.lora_a = Tensor(
            rng.normal(0, 1.0 / np.sqrt(self.in_features), (rank, self.in_features)).astype(np.float32),
            requires_grad=True,
            name=self.name + ".lora_a",
        )
        self.lora_b = Tensor(
            np.zeros((self.out_features, rank), dtype=np.float32), requires_grad=True, name=self.name + ".lora_b"
        )
        self.lora_scaling = alpha / rank
        self.merged = False

    @property
    def has_lora(self) -> bool:
        return self.lora_a is not None

    def merge_lora(self):
        if not self.has_lora or self.merged:
            return
        self.weight.data = self.weight.data + self.lora_scaling * (self.lora_b.data @ self.lora_a.data)
        self.merged = True

    def unmerge_lora(self):
        if not self.has_lora or not self.merged:
            return
        self.weight.data = self.weight.data - self.lora_scaling * (self.lora_b.data @ self.lora_a.data)
        self.merged = False

    def __call__(self, x: Tensor) -> Tensor:
        out = x @ self.weight.T + self.bias
        if self.has_lora and not self.merged:
            out = out + (x @ self.lora_a.T @ self.lora_b.T) * self.lora_scaling
        return out

    def parameters(self) -> list[Tensor]:
        params = [self.weight, self.bias]
        if self.has_lora:
            params += [self.lora_a, self.lora_b]
        return params


class Block:
    def __init__(self, config: ModelConfig, rng: np.random.Generator, index: int):
        d = config.d_model
        prefix = f"blocks.{index}"
        self.config = config
        self.ln1_gamma = Tensor(np.ones(d, dtype=np.float32), requires_grad=True, name=prefix + ".ln1.gamma")
        self.ln1_beta = Tensor(np.zeros(d, dtype=np.float32), requires_grad=True, name=prefix + ".ln1.beta")
        self.ln2_gamma = Tensor(np.ones(d, dtype=np.float32), requires_grad=True, name=prefix + ".ln2.gamma")
        self.ln2_beta = Tensor(np.zeros(d, dtype=np.float32), requires_grad=True, name=prefix + ".ln2.beta")
        self.linears = {
            "attn.q": Linear(d, d, rng, prefix + ".attn.q"),
            "attn.k": Linear(d, d, rng, prefix + ".attn.k"),
            "attn.v": Linear(d, d, rng, prefix + ".attn.v"),
            "attn.out": Linear(d, d, rng, prefix + ".attn.out"),
            "mlp.fc": Linear(d, config.d_ff, rng, prefix + ".mlp.fc"),
            "mlp.proj": Linear(config.d_ff, d, rng, prefix + ".mlp.proj"),
        }

    def __call__(self, x: Tensor) -> Tensor:
        cfg = self.config
        batch, steps, d = x.shape
        head_dim = d // cfg.n_head
        h = x.layernorm(self.ln1_gamma, self.ln1_beta)

        def split_heads(t: Tensor) -> Tensor:
            return t.reshape(batch, steps, cfg.n_head, head_dim).transpose((0, 2, 1, 3))

        q = split_heads(self.linears["attn.q"](h))
        k = split_heads(self.linears["attn.k"](h))
        v = split_heads(self.linears["attn.v"](h))
        scores = (q @ k.transpose((0, 1, 3, 2))) * (1.0 / np.sqrt(head_dim))
        mask = np.triu(np.full((steps, steps), -1e9, dtype=x.data.dtype), k=1)
        attn = (scores + mask).softmax()
        merged = (attn @ v).transpose((0, 2, 1, 3)).reshape(batch, steps, d)
        x = x + self.linears["attn.out"](merged)
        h = x.layernorm(self.ln2_gamma, self.ln2_beta)
        x = x + self.linears["mlp.proj"](self.linears["mlp.fc"](h).gelu())
        return x

    def parameters(self) -> list[Tensor]:
        params = [self.ln1_gamma, self.ln1_beta, self.ln2_gamma, self.ln2_beta]
        for linear in self.linears.values():
            params += linear.parameters()
        return params


class TinyTransformer:
    def __init__(self, config: ModelConfig, seed: int = 7):
        self.config = config
        rng = np.random.default_rng(seed)
        d = config.d_model
        self.tok_emb = Tensor(
            rng.normal(0, 0.02, (config.vocab_size, d)).astype(np.float32), requires_grad=True, name="tok_emb"
        )
        self.pos_emb = Tensor(
            rng.normal(0, 0.02, (config.context, d)).astype(np.float32), requires_grad=True, name="pos_emb"
        )
        self.blocks = [Block(config, rng, i) for i in range(config.n_layer)]
        self.ln_f_gamma = Tensor(np.ones(d, dtype=np.float32), requires_grad=True, name="ln_f.gamma")
        self.ln_f_beta = Tensor(np.zeros(d, dtype=np.float32), requires_grad=True, name="ln_f.beta")
        self.head = Linear(d, config.vocab_size, rng, "head")

    # -- forward ---------------------------------------------------------
    def forward(self, ids: np.ndarray) -> Tensor:
        """ids: (batch, steps) int array -> logits Tensor (batch, steps, vocab)."""
        ids = np.asarray(ids)
        steps = ids.shape[1]
        if steps > self.config.context:
            raise ValueError(f"sequence length {steps} exceeds context {self.config.context}")
        x = embedding(self.tok_emb, ids) + embedding(self.pos_emb, np.arange(steps))
        for block in self.blocks:
            x = block(x)
        x = x.layernorm(self.ln_f_gamma, self.ln_f_beta)
        return self.head(x)

    # -- parameters ------------------------------------------------------
    def parameters(self) -> list[Tensor]:
        params = [self.tok_emb, self.pos_emb]
        for block in self.blocks:
            params += block.parameters()
        params += [self.ln_f_gamma, self.ln_f_beta]
        params += self.head.parameters()
        return params

    def trainable_parameters(self) -> list[Tensor]:
        return [p for p in self.parameters() if p.requires_grad]

    def parameter_count(self, trainable_only: bool = False) -> int:
        params = self.trainable_parameters() if trainable_only else self.parameters()
        return int(sum(p.data.size for p in params))

    def zero_grad(self):
        for p in self.parameters():
            p.zero_grad()

    # -- LoRA ------------------------------------------------------------
    def linears(self) -> dict[str, Linear]:
        found = {}
        for i, block in enumerate(self.blocks):
            for suffix, linear in block.linears.items():
                found[f"blocks.{i}.{suffix}"] = linear
        found["head"] = self.head
        return found

    def freeze_base(self):
        for p in self.parameters():
            p.requires_grad = False

    def add_lora(self, config: LoRAConfig, seed: int = 11) -> list[str]:
        """Freeze the base model and attach adapters to the target linears.

        Returns the names of the adapted layers. After this call the only
        trainable parameters are the LoRA A/B matrices.
        """
        self.freeze_base()
        rng = np.random.default_rng(seed)
        adapted = []
        for name, linear in self.linears().items():
            suffix = name.split(".", 2)[-1] if name.startswith("blocks.") else name
            if suffix in config.targets or name in config.targets:
                linear.add_lora(config.rank, config.alpha, rng)
                adapted.append(name)
        if not adapted:
            raise ValueError(f"no layers matched LoRA targets {config.targets}")
        return adapted

    def merge_lora(self):
        for linear in self.linears().values():
            linear.merge_lora()

    def unmerge_lora(self):
        for linear in self.linears().values():
            linear.unmerge_lora()
