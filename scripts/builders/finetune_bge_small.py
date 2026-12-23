"""Contrastive fine-tuning trainer for BAAI/bge-small-en-v1.5 on NUS course triplets (Phase 2B).

Uses ``sentence-transformers`` v3 + ``CachedMultipleNegativesRankingLoss`` (GradCache InfoNCE)
so effective batch_size=64 fits comfortably inside an RTX 3060 (6 GB VRAM) with fp16.

Usage:
    python scripts/builders/finetune_bge_small.py --epochs 2 --batch-size 64 --mini-batch-size 8
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from embedding_finetune_data import BGE_QUERY_PREFIX
from index_chunks import ROOT, write_json


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def build_hf_datasets(train_rows: list[dict[str, Any]]):
    """Build HuggingFace Dataset of (anchor, positive[, negative]) with BGE query prefix."""
    from datasets import Dataset

    triplets = [r for r in train_rows if r.get("negative")]
    pairs = [r for r in train_rows if not r.get("negative")]

    # Prefer triplets when >= 70% have verified hard negatives; otherwise mix cleanly via pairs
    # (or pass a dict of datasets to SentenceTransformerTrainer!).
    out: dict[str, Dataset] = {}
    if triplets:
        out["triplets"] = Dataset.from_dict({
            "anchor": [BGE_QUERY_PREFIX + r["query"] for r in triplets],
            "positive": [r["positive"] for r in triplets],
            "negative": [r["negative"] for r in triplets],
        })
    if pairs:
        out["pairs"] = Dataset.from_dict({
            "anchor": [BGE_QUERY_PREFIX + r["query"] for r in pairs],
            "positive": [r["positive"] for r in pairs],
        })
    return out


def build_margin_mse_dataset(train_rows: list[dict[str, Any]]):
    """Build HuggingFace Dataset of (anchor, positive, negative, label=teacher_margin) for MarginMSELoss."""
    from datasets import Dataset

    valid = [
        r for r in train_rows
        if r.get("negative") and r.get("teacher_margin") is not None
    ]
    if not valid:
        raise ValueError(
            "No rows with both 'negative' and 'teacher_margin' found. "
            "Run build_finetune_dataset.py without --no-teacher-margin first."
        )
    return Dataset.from_dict({
        "anchor": [BGE_QUERY_PREFIX + r["query"] for r in valid],
        "positive": [r["positive"] for r in valid],
        "negative": [r["negative"] for r in valid],
        "label": [float(r["teacher_margin"]) for r in valid],
    })


def apply_lora_adapters(
    model: Any,
    *,
    r: int = 8,
    alpha: int = 16,
    dropout: float = 0.1,
    target_modules: tuple[str, ...] = ("query", "key", "value"),
) -> tuple[int, int]:
    """Attach PEFT LoRA adapters (h = W0*x + (alpha/r)*B*A*x) to the underlying Transformer.

    Freezes 100% of W0 and returns ``(trainable_params, total_params)``.
    """
    from peft import LoraConfig, TaskType, get_peft_model

    if r <= 0 or alpha <= 0:
        raise ValueError(f"LoRA r and alpha must be positive, got r={r}, alpha={alpha}")
    first_module = model[0] if hasattr(model, "__getitem__") else model
    auto_model = getattr(first_module, "auto_model", None)
    if auto_model is None:
        raise ValueError("Could not locate underlying transformer auto_model for LoRA")

    lora_cfg = LoraConfig(
        task_type=TaskType.FEATURE_EXTRACTION,
        r=r,
        lora_alpha=alpha,
        lora_dropout=dropout,
        target_modules=list(target_modules),
        bias="none",
    )
    if hasattr(model, "add_adapter"):
        model.add_adapter(lora_cfg)
    else:
        first_module.auto_model = get_peft_model(auto_model, lora_cfg)
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, total


def merge_lora_adapters(model: Any) -> None:
    """Merge trained LoRA adapters into W0 (W_merged = W0 + (alpha/r)*B*A) for zero-overhead inference."""
    first_module = model[0] if hasattr(model, "__getitem__") else model
    merged = None
    for attr in ("model", "auto_model"):
        inner = getattr(first_module, attr, None)
        if inner is not None and hasattr(inner, "merge_and_unload"):
            merged = inner.merge_and_unload()
            setattr(first_module, attr, merged)
        elif merged is not None and hasattr(first_module, attr):
            setattr(first_module, attr, merged)


def build_ir_evaluator(val_rows: list[dict[str, Any]], *, name: str = "nus_val"):
    """Build an InformationRetrievalEvaluator over the held-out document-split validation set."""
    try:
        from sentence_transformers.sentence_transformer.evaluation import InformationRetrievalEvaluator
    except ImportError:
        from sentence_transformers.evaluation import InformationRetrievalEvaluator

    queries: dict[str, str] = {}
    corpus: dict[str, str] = {}
    relevant_docs: dict[str, set[str]] = {}

    for idx, row in enumerate(val_rows):
        qid = f"q{idx}"
        pid = str(row.get("positive_chunk_id") or f"p{idx}")
        queries[qid] = BGE_QUERY_PREFIX + row["query"]
        corpus[pid] = row["positive"]
        relevant_docs.setdefault(qid, set()).add(pid)
        if row.get("negative"):
            nid = f"neg_{idx}"
            corpus[nid] = row["negative"]

    return InformationRetrievalEvaluator(
        queries=queries,
        corpus=corpus,
        relevant_docs=relevant_docs,
        name=name,
        mrr_at_k=[3, 5, 10],
        precision_recall_at_k=[3, 5, 10],
        accuracy_at_k=[1, 3, 5, 10],
        show_progress_bar=False,
    )


def freeze_bottom_transformer_layers(model: Any, num_layers: int) -> tuple[int, int]:
    """Freeze token/position embeddings and the bottom ``num_layers`` Transformer blocks.

    Returns ``(trainable_params, total_params)`` so callers can log and verify parameter counts.
    """
    if num_layers > 0:
        auto_model = getattr(model[0], "auto_model", None) if hasattr(model, "__getitem__") else getattr(model, "auto_model", model)
        if auto_model is None:
            raise ValueError("Could not locate underlying transformer auto_model for layer freezing")
        if hasattr(auto_model, "embeddings"):
            for param in auto_model.embeddings.parameters():
                param.requires_grad = False
        encoder = getattr(auto_model, "encoder", None)
        layers = getattr(encoder, "layer", None) if encoder is not None else None
        if layers is None:
            raise ValueError("Underlying transformer does not expose encoder.layer")
        for layer in list(layers)[:num_layers]:
            for param in layer.parameters():
                param.requires_grad = False

    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, total


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path,
                        default=ROOT / "processed" / "finetune")
    parser.add_argument("--base-model", default="BAAI/bge-small-en-v1.5")
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / "models" / "bge-small-en-v1.5-nus-ft")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--mini-batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--warmup-ratio", type=float, default=0.10)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--loss", choices=("mnrl", "margin_mse"), default="mnrl",
                        help="Loss function: 'mnrl' (GradCache InfoNCE) or 'margin_mse' (Cross-Encoder distillation)")
    parser.add_argument("--scale", type=float, default=20.0,
                        help="Cosine similarity scale (1/tau for InfoNCE, or logit-alignment multiplier for MarginMSE)")
    parser.add_argument("--freeze-bottom-layers", type=int, default=0,
                        help="Freeze embeddings + bottom N Transformer layers (e.g. 9 for top-3 only)")
    parser.add_argument("--lora", action="store_true",
                        help="Enable PEFT LoRA adapters (h = W0*x + (alpha/r)*B*A*x) on attention Q/K/V")
    parser.add_argument("--lora-r", type=int, default=8, help="LoRA rank r")
    parser.add_argument("--lora-alpha", type=int, default=16, help="LoRA scaling alpha")
    parser.add_argument("--lora-dropout", type=float, default=0.1, help="LoRA dropout probability")
    parser.add_argument("--eval-steps", type=int, default=0,
                        help="Evaluate/save every N steps (0 = evaluate once per epoch)")
    parser.add_argument("--early-stopping-patience", type=int, default=0,
                        help="Stop after P non-improving evaluations (0 = disabled)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    import torch
    from sentence_transformers import (
        SentenceTransformer,
        SentenceTransformerTrainer,
        SentenceTransformerTrainingArguments,
        util,
    )
    from transformers import EarlyStoppingCallback
    try:
        from sentence_transformers.sentence_transformer.losses import (
            CachedMultipleNegativesRankingLoss,
            MarginMSELoss,
        )
        from sentence_transformers.sentence_transformer.training_args import BatchSamplers
    except ImportError:
        from sentence_transformers.losses import (
            CachedMultipleNegativesRankingLoss,
            MarginMSELoss,
        )
        from sentence_transformers.training_args import BatchSamplers

    train_rows = _load_jsonl(args.data_dir / "train.jsonl")
    val_rows = _load_jsonl(args.data_dir / "val.jsonl")
    if not train_rows or not val_rows:
        raise SystemExit(
            f"Empty train/val dataset in {args.data_dir}. Run build_finetune_dataset.py first.")

    use_cuda = torch.cuda.is_available()
    device = "cuda" if use_cuda else "cpu"
    print(
        f"Training {args.base_model} on {device} "
        f"({torch.cuda.get_device_name(0) if use_cuda else 'CPU'}) | "
        f"train={len(train_rows)}, val={len(val_rows)}, epochs={args.epochs}, "
        f"batch={args.batch_size} (mini={args.mini_batch_size}), lr={args.lr}",
        flush=True,
    )

    model = SentenceTransformer(args.base_model, device=device)
    model.max_seq_length = 512

    if args.lora:
        trainable_params, total_params = apply_lora_adapters(
            model,
            r=args.lora_r,
            alpha=args.lora_alpha,
            dropout=args.lora_dropout,
        )
        print(
            f"Enabled LoRA (r={args.lora_r}, alpha={args.lora_alpha}, dropout={args.lora_dropout}): "
            f"{trainable_params:,} / {total_params:,} trainable ({trainable_params / max(total_params, 1):.2%})",
            flush=True,
        )
    else:
        trainable_params, total_params = freeze_bottom_transformer_layers(model, args.freeze_bottom_layers)
        if args.freeze_bottom_layers > 0:
            print(
                f"Froze embeddings + bottom {args.freeze_bottom_layers} layers: "
                f"{trainable_params:,} / {total_params:,} trainable ({trainable_params / max(total_params, 1):.1%})",
                flush=True,
            )

    evaluator = build_ir_evaluator(val_rows, name="nus_val")

    # Baseline (Epoch 0) validation metrics before any weight update
    t0 = time.perf_counter()
    base_metrics = evaluator(model)
    print(
        f"[Epoch 0 Baseline] val MRR@10={base_metrics.get('nus_val_cosine_mrr@10', 0):.4f} "
        f"| Recall@5={base_metrics.get('nus_val_cosine_recall@5', 0):.4f} "
        f"| Recall@10={base_metrics.get('nus_val_cosine_recall@10', 0):.4f}",
        flush=True,
    )

    if args.loss == "margin_mse":
        train_ds = build_margin_mse_dataset(train_rows)
        scale_val = float(args.scale)
        loss = MarginMSELoss(
            model=model,
            similarity_fct=lambda a, b: scale_val * util.pairwise_cos_sim(a, b),
        )
        batch_sampler = BatchSamplers.BATCH_SAMPLER
        print(f"Using MarginMSELoss (scale={scale_val}) on {len(train_ds)} teacher-scored triplets", flush=True)
    else:
        train_datasets = build_hf_datasets(train_rows)
        train_ds = train_datasets if len(train_datasets) > 1 else next(iter(train_datasets.values()))
        loss = CachedMultipleNegativesRankingLoss(
            model=model,
            mini_batch_size=args.mini_batch_size,
            scale=args.scale,
        )
        batch_sampler = BatchSamplers.NO_DUPLICATES

    eval_strategy = "steps" if args.eval_steps > 0 else "epoch"
    callbacks = (
        [EarlyStoppingCallback(early_stopping_patience=args.early_stopping_patience)]
        if args.early_stopping_patience > 0
        else []
    )

    train_args = SentenceTransformerTrainingArguments(
        output_dir=str(args.output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        learning_rate=args.lr,
        warmup_steps=args.warmup_ratio,
        weight_decay=args.weight_decay,
        lr_scheduler_type="cosine",
        fp16=use_cuda,
        bf16=False,
        batch_sampler=batch_sampler,
        eval_strategy=eval_strategy,
        save_strategy=eval_strategy,
        eval_steps=args.eval_steps if args.eval_steps > 0 else None,
        save_steps=args.eval_steps if args.eval_steps > 0 else None,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_nus_val_cosine_mrr@10",
        greater_is_better=True,
        logging_steps=5,
        seed=args.seed,
        report_to=[],
    )

    trainer = SentenceTransformerTrainer(
        model=model,
        args=train_args,
        train_dataset=train_ds,
        loss=loss,
        evaluator=evaluator,
        callbacks=callbacks,
    )
    trainer.train()

    if args.lora:
        merge_lora_adapters(model)

    final_metrics = evaluator(model)
    elapsed_s = round(time.perf_counter() - t0, 2)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(args.output_dir))

    summary = {
        "base_model": args.base_model,
        "output_dir": str(args.output_dir),
        "device": device,
        "gpu_name": torch.cuda.get_device_name(0) if use_cuda else None,
        "loss": args.loss,
        "scale": args.scale,
        "lora": args.lora,
        "lora_r": args.lora_r if args.lora else None,
        "lora_alpha": args.lora_alpha if args.lora else None,
        "lora_dropout": args.lora_dropout if args.lora else None,
        "train_examples": len(train_rows),
        "val_examples": len(val_rows),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "mini_batch_size": args.mini_batch_size,
        "lr": args.lr,
        "eval_steps": args.eval_steps,
        "early_stopping_patience": args.early_stopping_patience,
        "freeze_bottom_layers": args.freeze_bottom_layers,
        "trainable_params": trainable_params,
        "total_params": total_params,
        "elapsed_seconds": elapsed_s,
        "baseline_val_metrics": base_metrics,
        "final_val_metrics": final_metrics,
    }
    write_json(args.output_dir / "training_summary.json", summary)
    print(
        f"\n[Finished in {elapsed_s}s] val MRR@10: "
        f"{base_metrics.get('nus_val_cosine_mrr@10', 0):.4f} -> {final_metrics.get('nus_val_cosine_mrr@10', 0):.4f} | "
        f"Recall@5: {base_metrics.get('nus_val_cosine_recall@5', 0):.4f} -> {final_metrics.get('nus_val_cosine_recall@5', 0):.4f}",
        flush=True,
    )
    print(f"Saved best model to: {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
