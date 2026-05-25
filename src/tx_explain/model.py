"""Model + tokenizer construction."""
from __future__ import annotations

from typing import Optional

from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)


def build_model_and_tokenizer(
    model_name: str,
    *,
    num_labels: int,
    problem_type: str = "single_label_classification",
    id2label: Optional[dict[int, str]] = None,
) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    """Construct an `AutoModelForSequenceClassification` + matching tokenizer.

    `model_name` may be a Hugging Face hub id or a local checkpoint directory.
    """
    label2id = {v: k for k, v in id2label.items()} if id2label else None
    config = AutoConfig.from_pretrained(
        model_name,
        num_labels=num_labels,
        problem_type=problem_type,
        id2label=id2label,
        label2id=label2id,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, config=config)
    return model, tokenizer
