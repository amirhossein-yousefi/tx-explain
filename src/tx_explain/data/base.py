"""Dataset specifications and registry types."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Protocol

from datasets import DatasetDict


@dataclass(frozen=True)
class DatasetSpec:
    """Static metadata describing a dataset."""

    name: str
    hf_path: str
    hf_config: Optional[str]
    text_col: str
    label_col: str
    label_names: list[str]
    default_model: str

    @property
    def num_labels(self) -> int:
        return len(self.label_names)


class LoaderFn(Protocol):
    def __call__(
        self,
        max_train: Optional[int] = None,
        train_val_ratio: float = 0.1,
        random_state: int = 42,
    ) -> DatasetDict: ...
