"""Matplotlib figures for token attributions."""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import torch
from matplotlib import pyplot as plt


def bar_plot(
    tokens: Sequence[str],
    attributions: torch.Tensor | Sequence[float],
    title: str = "Token attributions",
    ax: Optional[plt.Axes] = None,
):
    """Bar chart of per-token attribution scores."""
    attrs = np.asarray(torch.as_tensor(attributions).detach().cpu())
    if ax is None:
        _, ax = plt.subplots(figsize=(max(6, len(tokens) * 0.4), 2.5))
    ax.bar(range(len(tokens)), attrs)
    ax.set_xticks(range(len(tokens)))
    ax.set_xticklabels(tokens, rotation=45, ha="right")
    ax.set_ylabel("Normalized attribution")
    ax.set_title(title)
    ax.figure.tight_layout()
    return ax
