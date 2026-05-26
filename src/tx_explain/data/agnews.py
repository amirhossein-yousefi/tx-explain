"""AG News loader (`ag_news` on Hugging Face). 4-class news topic classification."""
from __future__ import annotations

from typing import Optional

from datasets import DatasetDict, load_dataset

from tx_explain.data.base import DatasetSpec

SPEC = DatasetSpec(
    name="agnews",
    hf_path="fancyzhx/ag_news",
    hf_config=None,
    text_col="text",
    label_col="label",
    label_names=["World", "Sports", "Business", "Sci/Tech"],
    default_model="distilbert-base-uncased",
)


def load(
    *,
    max_train: Optional[int] = None,
    train_val_ratio: float = 0.1,
    random_state: int = 42,
) -> DatasetDict:
    raw = load_dataset(SPEC.hf_path)
    # AG News has train/test only; carve val out of train.
    train_split = raw["train"].shuffle(seed=random_state)
    if max_train is not None:
        train_split = train_split.select(range(min(max_train, len(train_split))))
    val_size = max(1, int(len(train_split) * train_val_ratio))
    val_split = train_split.select(range(val_size))
    new_train = train_split.select(range(val_size, len(train_split)))
    return DatasetDict({"train": new_train, "validation": val_split, "test": raw["test"]})


# Register on import.
from tx_explain.data import register  # noqa: E402

register(SPEC, load)
