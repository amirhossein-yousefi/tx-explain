"""Fine-tuning pipeline: HF Trainer + EarlyStopping + F1 metric."""
from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path

import evaluate
import numpy as np
from transformers import (
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    EvalPrediction,
    Trainer,
    TrainingArguments,
)

from tx_explain.config import ExperimentConfig
from tx_explain.data import get_spec, load as load_dataset
from tx_explain.model import build_model_and_tokenizer
from tx_explain.tracking import maybe_init_mlflow, trainer_report_targets


def _make_compute_metrics(metric_name: str, average: str):
    metric = evaluate.load(metric_name)

    def compute_metrics(p: EvalPrediction):
        preds = p.predictions[0] if isinstance(p.predictions, tuple) else p.predictions
        preds = np.argmax(preds, axis=-1)
        return metric.compute(predictions=preds, references=p.label_ids, average=average)

    return compute_metrics


def fine_tune(cfg: ExperimentConfig) -> str:
    """Train and save a model. Returns the path to the best checkpoint directory."""
    spec = get_spec(cfg.dataset)
    model_name = cfg.model_name or spec.default_model

    spec, raw = load_dataset(
        cfg.dataset,
        max_train=cfg.max_train,
        train_val_ratio=cfg.train_val_ratio,
        random_state=cfg.random_state,
    )

    id2label = {i: name for i, name in enumerate(spec.label_names)}
    model, tokenizer = build_model_and_tokenizer(
        model_name,
        num_labels=spec.num_labels,
        problem_type=cfg.problem_type,
        id2label=id2label,
    )

    def tokenize(batch):
        enc = tokenizer(
            batch[spec.text_col],
            truncation=True,
            max_length=cfg.max_length,
        )
        enc["labels"] = batch[spec.label_col]
        return enc

    encoded = raw.map(
        tokenize,
        batched=True,
        remove_columns=raw["train"].column_names,
    )

    if cfg.max_eval is not None:
        if len(encoded["validation"]) > cfg.max_eval:
            encoded["validation"] = encoded["validation"].select(range(cfg.max_eval))
        if "test" in encoded and len(encoded["test"]) > cfg.max_eval:
            encoded["test"] = encoded["test"].select(range(cfg.max_eval))

    data_collator = DataCollatorWithPadding(tokenizer)

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = Path(cfg.output_dir) / cfg.dataset / timestamp
    out_dir.mkdir(parents=True, exist_ok=True)

    maybe_init_mlflow(experiment_name=f"tx-explain/{cfg.dataset}")

    args = TrainingArguments(
        output_dir=str(out_dir),
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=cfg.learning_rate,
        per_device_train_batch_size=cfg.batch_size,
        per_device_eval_batch_size=cfg.eval_batch_size,
        num_train_epochs=cfg.num_train_epochs,
        weight_decay=cfg.weight_decay,
        warmup_ratio=cfg.warmup_ratio,
        load_best_model_at_end=True,
        metric_for_best_model=cfg.metric_name,
        save_total_limit=2,
        seed=cfg.random_state,
        report_to=trainer_report_targets(),
        logging_dir=str(out_dir / "logs"),
        logging_steps=50,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=encoded["train"],
        eval_dataset=encoded["validation"],
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=_make_compute_metrics(cfg.metric_name, cfg.metric_average),
        callbacks=[EarlyStoppingCallback(early_stopping_patience=cfg.early_stopping_patience)],
    )

    trainer.train()

    if "test" in encoded:
        test_metrics = trainer.evaluate(encoded["test"], metric_key_prefix="test")
        print({k: v for k, v in test_metrics.items() if not k.startswith("test_runtime")})

    # `load_best_model_at_end=True` already swapped to the best checkpoint.
    best_dir = out_dir / "best"
    trainer.save_model(str(best_dir))
    tokenizer.save_pretrained(str(best_dir))
    return str(best_dir)
