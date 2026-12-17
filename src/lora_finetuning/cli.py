"""End-to-end demo: pretrain on the base corpus, LoRA-tune on the style corpus.

All text is original sample data written for this repo. Losses printed here
are measured from the actual run; the model is tiny (~20k parameters) and the
corpora are a few kilobytes, so treat this as a mechanics demonstration, not
a language-model quality claim.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .model import LoRAConfig, ModelConfig, TinyTransformer
from .tokenizer import CharTokenizer
from .train import evaluate_loss, generate, train_steps

DATA_DIR = Path(__file__).resolve().parents[2] / "data"


def load_corpora(data_dir: Path = DATA_DIR) -> tuple[str, str]:
    base = (data_dir / "base_corpus.txt").read_text(encoding="utf-8")
    style = (data_dir / "style_corpus.txt").read_text(encoding="utf-8")
    return base, style


def run_demo(pretrain_steps: int = 300, lora_steps: int = 200, seed: int = 7, rank: int = 4, alpha: float = 8.0) -> dict:
    base_text, style_text = load_corpora()
    tokenizer = CharTokenizer(base_text + style_text)
    base_ids = tokenizer.encode(base_text)
    style_ids = tokenizer.encode(style_text)

    model = TinyTransformer(ModelConfig(vocab_size=tokenizer.vocab_size), seed=seed)
    total_params = model.parameter_count()

    pretrain_history = train_steps(model, base_ids, pretrain_steps, lr=1e-2, seed=seed)
    base_loss_on_base = evaluate_loss(model, base_ids)
    base_loss_on_style = evaluate_loss(model, style_ids)
    prompt = "Today we "
    before = tokenizer.decode(generate(model, tokenizer.encode(prompt), 80, temperature=0.7, seed=seed))

    adapted = model.add_lora(LoRAConfig(rank=rank, alpha=alpha), seed=seed + 4)
    lora_trainable = model.parameter_count(trainable_only=True)
    lora_history = train_steps(model, style_ids, lora_steps, lr=1e-2, seed=seed + 1)
    lora_loss_on_style = evaluate_loss(model, style_ids)
    lora_loss_on_base = evaluate_loss(model, base_ids)
    after = tokenizer.decode(generate(model, tokenizer.encode(prompt), 80, temperature=0.7, seed=seed))

    model.merge_lora()
    merged_loss_on_style = evaluate_loss(model, style_ids)
    model.unmerge_lora()

    return {
        "seed": seed,
        "vocab_size": tokenizer.vocab_size,
        "total_parameters": total_params,
        "lora_rank": rank,
        "lora_alpha": alpha,
        "adapted_layers": adapted,
        "lora_trainable_parameters": lora_trainable,
        "lora_trainable_percent": round(100.0 * lora_trainable / total_params, 2),
        "pretrain_steps": pretrain_steps,
        "pretrain_history": pretrain_history,
        "base_loss_on_base_corpus": round(base_loss_on_base, 4),
        "base_loss_on_style_corpus": round(base_loss_on_style, 4),
        "lora_steps": lora_steps,
        "lora_history": lora_history,
        "lora_loss_on_style_corpus": round(lora_loss_on_style, 4),
        "lora_loss_on_base_corpus": round(lora_loss_on_base, 4),
        "merged_loss_on_style_corpus": round(merged_loss_on_style, 4),
        "prompt": prompt,
        "generation_before_lora": before,
        "generation_after_lora": after,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="lora-finetune", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    demo = sub.add_parser("demo", help="pretrain, LoRA fine-tune, and report")
    demo.add_argument("--pretrain-steps", type=int, default=300)
    demo.add_argument("--lora-steps", type=int, default=200)
    demo.add_argument("--seed", type=int, default=7)
    demo.add_argument("--rank", type=int, default=4)
    demo.add_argument("--alpha", type=float, default=8.0)
    demo.add_argument("--out", type=Path, default=None, help="also write results JSON here")
    args = parser.parse_args(argv)

    result = run_demo(args.pretrain_steps, args.lora_steps, args.seed, args.rank, args.alpha)
    print("=== Tiny transformer + LoRA demo (original sample corpora) ===")
    print(f"vocab={result['vocab_size']} chars  total parameters={result['total_parameters']:,}")
    print(f"pretrain {result['pretrain_steps']} steps: " + "  ".join(
        f"step {h['step']} loss {h['loss']:.3f}" for h in result["pretrain_history"][:: max(1, len(result['pretrain_history']) // 5)][:6]
    ))
    print(f"base model loss: base corpus {result['base_loss_on_base_corpus']:.4f} | style corpus {result['base_loss_on_style_corpus']:.4f}")
    print(f"generation before LoRA: {result['generation_before_lora']!r}")
    print(
        f"LoRA rank={result['lora_rank']} alpha={result['lora_alpha']} on {len(result['adapted_layers'])} layers: "
        f"{result['lora_trainable_parameters']:,} trainable of {result['total_parameters']:,} "
        f"({result['lora_trainable_percent']}%)"
    )
    print(f"lora train {result['lora_steps']} steps: " + "  ".join(
        f"step {h['step']} loss {h['loss']:.3f}" for h in result["lora_history"][:: max(1, len(result['lora_history']) // 5)][:6]
    ))
    print(f"after LoRA loss: style corpus {result['lora_loss_on_style_corpus']:.4f} | base corpus {result['lora_loss_on_base_corpus']:.4f}")
    print(f"merged-adapter style loss: {result['merged_loss_on_style_corpus']:.4f} (should match LoRA loss)")
    print(f"generation after LoRA:  {result['generation_after_lora']!r}")
    if args.out:
        args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
