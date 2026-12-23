# LoRA Fine-Tuning From Scratch

A tiny transformer language model in pure NumPy — including a hand-written
reverse-mode autodiff engine — pretrained on a small original corpus, then
fine-tuned with **LoRA** (low-rank adaptation) on a second style corpus while
the base weights stay frozen.

No PyTorch, no TensorFlow, no autograd library. Every gradient in this repo
is computed by the autodiff engine in `src/lora_finetuning/autodiff.py` and
verified against finite differences in the tests.

> **Honesty note:** this is a mechanics demonstration. The model has ~20k
> parameters, the corpora are a few kilobytes of original sample sentences
> written for this repo, and generated text is character-level babble with
> recognizable fragments — not fluent language. All losses below are measured
> from the actual seeded demo run, not estimated.

## What it does

1. **Character tokenizer** built from the corpus alphabet (37 chars here).
2. **Pretraining** — a 2-layer, 4-head, d_model=32 decoder-only transformer
   (pre-norm blocks, causal multi-head attention, GELU MLP, learned position
   embeddings) trained with Adam, warmup + cosine decay, and gradient clipping
   on `data/base_corpus.txt` (plain engineering-English sentences).
3. **LoRA fine-tuning** — base weights frozen; rank-4 adapters
   (`(alpha/r) · B@A`, alpha=8) attached to the query, value, and MLP input
   projections of both blocks, trained on `data/style_corpus.txt`
   (nautical "captain's log" sentences). Only **1,792 of 20,581 parameters
   (8.71%)** train in this phase.
4. **Merge / unmerge** — adapters fold into the base weights
   (`W += (alpha/r)·B@A`) with identical outputs, and unfold again.
5. **Generation** before/after LoRA from the same prompt and seed, plus a
   JSON results file with full loss histories.
6. **Adapter-only checkpoints** — save just the LoRA A/B matrices (1,792
   parameters at the demo config) to one `.npz` file and load them onto a
   fresh copy of the base model with identical logits; the base weights
   are neither stored nor touched.

## The math, briefly

For a frozen pretrained weight `W ∈ R^(out×in)`, LoRA learns a low-rank
update instead of a full fine-tune:

```
W' = W + (alpha / r) · B @ A,   A ∈ R^(r×in),  B ∈ R^(out×r),  r << min(in, out)
```

- `A` is initialized randomly, `B` at zero, so the adapter is an **exact
  no-op at initialization** (tested).
- Trainable parameters per adapted layer drop from `in·out` to `r·(in+out)`.
- Because the update is just a matrix, it can be **merged** into `W` for
  zero-overhead inference, or swapped per task while sharing one base model.
- Attention is standard scaled dot-product with a causal mask:
  `softmax(QKᵀ/√d_head + mask) V`, computed per head and concatenated.

## Quickstart

```bash
pip install -e ".[dev]"
lora-finetune demo                 # full run, ~1 minute on CPU
lora-finetune demo --out results.json
python -m pytest -q                # 57 tests
```

No API keys, no downloads, fully offline and seeded/deterministic.

## Verified demo output (seed 7)

```
=== Tiny transformer + LoRA demo (original sample corpora) ===
vocab=37 chars  total parameters=20,581
pretrain 300 steps: step 1 loss 4.118  step 50 loss 2.314  step 100 loss 2.181  step 150 loss 2.084  step 200 loss 1.873  step 250 loss 1.667
base model loss: base corpus 1.7013 | style corpus 2.4724
generation before LoRA: 'Today we the mobe ore.\nThiteh che metend alean the rour the rand.\nToday we sat the courn '
LoRA rank=4 alpha=8.0 on 6 layers: 1,792 trainable of 20,581 (8.71%)
lora train 200 steps: step 1 loss 2.488  step 50 loss 2.077  step 100 loss 1.853  step 150 loss 1.806  step 200 loss 1.734
after LoRA loss: style corpus 1.7711 | base corpus 2.0583
merged-adapter style loss: 1.7711 (should match LoRA loss)
generation after LoRA:  'Today we sthe t the ecas wint bocan weeea che Weans the sis the forte the faes sis asts a'
```

Reading the numbers:

- Pretraining takes base-corpus loss from ~4.12 to **1.70**; the unseen style
  corpus sits at **2.47** — the domain gap LoRA has to close.
- Training only the 8.71% adapter parameters brings style loss to **1.77**,
  while base-corpus loss rises to 2.06 (the expected style/forgetting
  trade-off, visible even at this scale).
- Merged-adapter loss matches adapter loss exactly (**1.7711**), confirming
  merge equivalence numerically, not just in unit tests.

## Layout

```
src/lora_finetuning/
  autodiff.py    reverse-mode autodiff over NumPy (matmul, softmax, layernorm, GELU, embedding, CE)
  tokenizer.py   character-level tokenizer
  model.py       TinyTransformer, Linear with LoRA adapter, merge/unmerge, freeze
  schedule.py    LR schedules: linear warmup + cosine decay, constant
  checkpoint.py  adapter-only save/load (.npz), validation, summaries
  train.py       Adam, batching, train loop, grad clipping, evaluation, sampling
  cli.py         demo: pretrain -> LoRA -> merge check -> JSON report
data/
  base_corpus.txt    original pretraining sentences
  style_corpus.txt   original fine-tuning sentences (different voice)
tests/               57 tests
```

## Learning-rate schedule and gradient clipping

Training uses **linear warmup + cosine decay** with **global
gradient-norm clipping** by default: warmup over the first 5% of
steps, cosine decay to 10% of the base lr, gradients clipped to norm
1.0. The schedule used to be hard-coded in the training loop; it is
now a small inspectable object (`WarmupCosineSchedule`, steps
1-indexed) and every knob is a `train_steps` option — defaults
reproduce the original behaviour exactly (pinned by a test against
the legacy formula).

```python
from lora_finetuning import WarmupCosineSchedule, train_steps

history = train_steps(model, ids, steps=300, lr=1e-2)          # defaults
history = train_steps(model, ids, steps=300, lr=1e-2,
                      warmup_ratio=0.1, min_lr_ratio=0.0,     # longer warmup, decay to 0
                      max_grad_norm=0.5)                      # tighter clipping
history = train_steps(model, ids, steps=300, schedule="constant",
                      max_grad_norm=None)                     # no decay, no clipping

schedule = WarmupCosineSchedule(base_lr=1e-2, total_steps=300)
schedule.lr_at(1), schedule.lr_at(15), schedule.lr_at(300)     # ramp -> peak -> floor
```

`schedule=` also accepts `"cosine"` (decay with no warmup) or any
object with an `lr_at(step)` method. History entries record the `lr`
actually used and the pre-clip `grad_norm` at each logged step, so a
run's schedule and gradient spikes are visible after the fact.
`clip_grad_norm(params, max_norm)` is exported for direct use; it
scales gradients in place only when the global norm exceeds the cap
and returns the pre-clip norm.

## Adapter checkpoints: save/load just the LoRA matrices

One frozen base, many small task adapters -- that only works if an
adapter can be persisted and swapped without copying the base model.
`save_adapter` writes only the A/B matrices plus rank/alpha/layer and
model-config metadata to a single `.npz` (atomically, via temp file +
rename); `load_adapter` re-attaches them to a fresh base:

```python
from lora_finetuning import (
    LoRAConfig, ModelConfig, TinyTransformer,
    adapter_summary, load_adapter, save_adapter,
)

model = TinyTransformer(ModelConfig(vocab_size=37), seed=7)
model.add_lora(LoRAConfig(rank=4, alpha=8.0))
# ... pretrain / fine-tune as in the demo ...
print(adapter_summary(model)["parameters"])   # 1792

save_adapter(model, "style-adapter.npz", metadata={"task": "style"})
fresh = TinyTransformer(ModelConfig(vocab_size=37), seed=7)  # same base
load_adapter(fresh, "style-adapter.npz")      # identical logits to `model`
```

Loading mirrors `add_lora` semantics: the base is frozen and the
loaded adapters are the trainable parameters; existing adapters on
the same layers are replaced, and extra adapters absent from the
checkpoint are an error unless `strict=False`. Everything is
validated *before* the model is touched -- format/version, model
config, layer set, every array shape and finiteness -- so a corrupt
or mismatched file raises `AdapterCheckpointError` and leaves the
model unchanged. Saving with no adapters, or with adapters merged
into the base (which would double-apply on load), is likewise an
error: `unmerge_lora()` first.

## Tests

- **Gradient checks** — every autodiff op (matmul incl. batched broadcast,
  add/mul broadcast, softmax, GELU, layernorm, transpose/reshape, embedding,
  cross-entropy) compared against central finite differences.
- **LoRA invariants** — no-op at init, only adapters trainable, exact
  trainable-parameter formula, frozen base bit-identical after training,
  merge/unmerge output equivalence after training.
- **Model** — forward shapes, causal-mask isolation (future tokens cannot
  change past logits), seeded determinism, generation length/determinism.
- **Training** — overfit-a-tiny-batch loss decrease, seeded run
  reproducibility, and a short end-to-end run where LoRA measurably reduces
  style-corpus loss.
- **Adapter checkpoints** — round-trip onto a fresh base reproduces
  logits exactly, checkpoint contains only adapter arrays, replace
  existing adapters, merged/no-adapter saves rejected, corrupt /
  wrong-version / config-mismatch / shape-mismatch loads rejected
  with the model untouched, strict vs non-strict extra layers.
- **Schedule & clipping** — default schedule pinned to the legacy
  hard-coded formula, warmup ramp/peak/cosine floor, floor clamping
  past the final step, option validation, clip scaling/direction/
  no-op, and history `lr`/`grad_norm` recording.

## Limitations

- Character-level, ~20k parameters, kilobyte corpora: output text is
  fragmentary by design. This demonstrates training mechanics, not quality.
- No dropout, weight decay, KV cache, or mixed precision; generation
  recomputes the full context each token (fine at context=32).
- The autodiff engine supports only the ops this model needs; it is not a
  general-purpose framework.
- Evaluation loss uses fixed-seed random windows from the same corpora
  (no held-out split), so it measures fit, not generalization.
- Single-process CPU NumPy; no GPU path.

## License

MIT © 2026 Shashank Narayandas
