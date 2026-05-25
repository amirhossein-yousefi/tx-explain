"""Experiment configuration: training and tokenization hyperparameters."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Optional


@dataclass
class ExperimentConfig:
    """Generic, dataset-agnostic experiment knobs.

    Per-dataset specifics (label set, text column, default base model) live in
    `tx_explain.data.base.DatasetSpec`, not here.
    """

    dataset: str = "agnews"  # registry key in tx_explain.data
    model_name: Optional[str] = None  # if None, falls back to the dataset's default_model

    max_length: int = 512
    batch_size: int = 8
    eval_batch_size: int = 32
    num_train_epochs: int = 3
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.06
    early_stopping_patience: int = 2

    random_state: int = 42
    train_val_ratio: float = 0.1  # fraction of train used as validation
    max_train: Optional[int] = None  # cap for quick smoke runs
    max_eval: Optional[int] = None

    output_dir: str = "runs"

    problem_type: str = "single_label_classification"
    metric_name: str = "f1"
    metric_average: str = "macro"

    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)
