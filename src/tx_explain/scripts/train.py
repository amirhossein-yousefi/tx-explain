"""CLI entrypoint: fine-tune a text classifier on a registered dataset."""
from __future__ import annotations

import argparse

from tx_explain.config import ExperimentConfig
from tx_explain.data import available
from tx_explain.train import fine_tune


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Fine-tune a transformer text classifier.")
    p.add_argument("--dataset", choices=available(), default="agnews")
    p.add_argument("--model", dest="model_name", default=None,
                   help="HF model id or local checkpoint dir. Default: the dataset's default_model.")
    p.add_argument("--epochs", type=int, default=3, dest="num_train_epochs")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--eval-batch-size", type=int, default=32)
    p.add_argument("--learning-rate", type=float, default=2e-5)
    p.add_argument("--max-length", type=int, default=512)
    p.add_argument("--max-train", type=int, default=None,
                   help="Cap the training set size (handy for smoke tests).")
    p.add_argument("--max-eval", type=int, default=None,
                   help="Cap the validation/test set sizes.")
    p.add_argument("--seed", type=int, default=42, dest="random_state")
    p.add_argument("--output-dir", default="runs")
    p.add_argument("--early-stopping-patience", type=int, default=2)
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    cfg = ExperimentConfig(
        dataset=args.dataset,
        model_name=args.model_name,
        max_length=args.max_length,
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        num_train_epochs=args.num_train_epochs,
        learning_rate=args.learning_rate,
        random_state=args.random_state,
        max_train=args.max_train,
        max_eval=args.max_eval,
        output_dir=args.output_dir,
        early_stopping_patience=args.early_stopping_patience,
    )
    best_dir = fine_tune(cfg)
    print(f"\nBest checkpoint saved to: {best_dir}")


if __name__ == "__main__":
    main()
