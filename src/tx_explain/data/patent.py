"""USPTO patent-classification loader (`ccdv/patent-classification` on Hugging Face).

9-way single-label classification on patent abstracts. Pairs naturally with
`anferico/bert-for-patents` as the base model.
"""
from __future__ import annotations

from typing import Optional

from datasets import DatasetDict, load_dataset

from tx_explain.data.base import DatasetSpec

# Labels are CPC top-level sections. The HF dataset stores integer labels 0-8;
# see https://huggingface.co/datasets/ccdv/patent-classification for the mapping.
LABEL_NAMES = [
    "Human Necessities",
    "Performing Operations; Transporting",
    "Chemistry; Metallurgy",
    "Textiles; Paper",
    "Fixed Constructions",
    "Mechanical Engineering; Lighting; Heating; Weapons; Blasting",
    "Physics",
    "Electricity",
    "General tagging of new or cross-sectional technology",
]

SPEC = DatasetSpec(
    name="patent",
    hf_path="ccdv/patent-classification",
    hf_config="abstract",
    text_col="text",
    label_col="label",
    label_names=LABEL_NAMES,
    default_model="anferico/bert-for-patents",
)


def load(
    *,
    max_train: Optional[int] = None,
    train_val_ratio: float = 0.1,
    random_state: int = 42,
) -> DatasetDict:
    raw = load_dataset(SPEC.hf_path, SPEC.hf_config, trust_remote_code=True)
    train_split = raw["train"].shuffle(seed=random_state)
    if max_train is not None:
        train_split = train_split.select(range(min(max_train, len(train_split))))

    # ccdv/patent-classification provides train/validation/test; if validation
    # exists, use it as-is. Otherwise, carve a slice off train.
    if "validation" in raw:
        val_split = raw["validation"]
        new_train = train_split
    else:
        val_size = max(1, int(len(train_split) * train_val_ratio))
        val_split = train_split.select(range(val_size))
        new_train = train_split.select(range(val_size, len(train_split)))

    return DatasetDict({"train": new_train, "validation": val_split, "test": raw["test"]})


# Register on import.
from tx_explain.data import register  # noqa: E402

register(SPEC, load)
