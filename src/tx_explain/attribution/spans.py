"""Locate the most-important contiguous token spans from an attribution vector."""
from __future__ import annotations

from typing import Sequence

import torch
from transformers import PreTrainedTokenizerBase


def highlight_top_coherent_spans(
    tokens: Sequence[str],
    attributions: torch.Tensor | Sequence[float],
    tokenizer: PreTrainedTokenizerBase,
    window_size: int = 5,
    top_k: int = 3,
) -> list[str]:
    """Return the `top_k` most important contiguous spans of `window_size` tokens.

    Importance = sum of |attribution| over the window.
    """
    attrs = torch.as_tensor(attributions).detach().cpu()
    tokens = list(tokens)

    if len(tokens) <= window_size:
        return [tokenizer.convert_tokens_to_string(tokens).strip()]

    window_scores = attrs.abs().unfold(0, window_size, 1).sum(dim=-1)
    _, top_starts = torch.topk(window_scores, k=min(top_k, window_scores.numel()))
    return [
        tokenizer.convert_tokens_to_string(tokens[s : s + window_size]).strip()
        for s in top_starts.tolist()
    ]
