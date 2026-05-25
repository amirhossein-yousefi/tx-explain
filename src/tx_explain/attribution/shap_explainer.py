"""SHAP via a Hugging Face text-classification pipeline."""
from __future__ import annotations

from typing import Optional

import shap
import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase, pipeline


def shap_explain(
    texts: list[str] | str,
    *,
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    label_names: list[str],
    device: Optional[torch.device] = None,
):
    """Return SHAP values for one or more inputs.

    Uses `pipeline("text-classification", function_to_apply="softmax")`, so SHAP
    values correspond to softmax probabilities.
    """
    if isinstance(texts, str):
        texts = [texts]
    device = device or next(model.parameters()).device
    model.eval()
    pipe = pipeline(
        "text-classification",
        model=model,
        tokenizer=tokenizer,
        return_all_scores=True,
        function_to_apply="softmax",
        device=device.index if device.type == "cuda" else -1,
    )
    explainer = shap.Explainer(pipe, output_names=label_names)
    return explainer(texts)
