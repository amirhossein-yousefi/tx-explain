"""Dataset registry. Each loader normalizes to columns (text, label)."""
from __future__ import annotations

from typing import Optional

from datasets import DatasetDict

from tx_explain.data.base import DatasetSpec, LoaderFn

_REGISTRY: dict[str, tuple[DatasetSpec, LoaderFn]] = {}


def register(spec: DatasetSpec, loader: LoaderFn) -> None:
    if spec.name in _REGISTRY:
        raise ValueError(f"Dataset already registered: {spec.name}")
    _REGISTRY[spec.name] = (spec, loader)


def available() -> list[str]:
    return sorted(_REGISTRY.keys())


def get_spec(name: str) -> DatasetSpec:
    if name not in _REGISTRY:
        raise KeyError(f"Unknown dataset {name!r}. Available: {available()}")
    return _REGISTRY[name][0]


def load(
    name: str,
    *,
    max_train: Optional[int] = None,
    train_val_ratio: float = 0.1,
    random_state: int = 42,
) -> tuple[DatasetSpec, DatasetDict]:
    if name not in _REGISTRY:
        raise KeyError(f"Unknown dataset {name!r}. Available: {available()}")
    spec, loader = _REGISTRY[name]
    ds = loader(max_train=max_train, train_val_ratio=train_val_ratio, random_state=random_state)
    return spec, ds


# Import side-effects: register built-in datasets.
from tx_explain.data import agnews as _agnews  # noqa: E402,F401
from tx_explain.data import patent as _patent  # noqa: E402,F401
