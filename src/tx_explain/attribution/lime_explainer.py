"""Word-level LIME for single-label transformer classifiers."""
from __future__ import annotations

from typing import Optional

import numpy as np
import torch
from lime.lime_text import LimeTextExplainer
from transformers import PreTrainedModel, PreTrainedTokenizerBase


def lime_explain(
    text: str,
    *,
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    label_names: list[str],
    target: Optional[int] = None,
    num_features: int = 10,
    num_samples: int = 1000,
    max_length: int = 512,
    device: Optional[torch.device] = None,
):
    """Return a `lime.explanation.Explanation` for one input.

    If `target` is None, uses the model's predicted class.
    """
    device = device or next(model.parameters()).device
    model.eval()

    def predict_proba(texts: list[str]) -> np.ndarray:
        enc = tokenizer(
            texts,
            padding=True,
            return_tensors="pt",
            max_length=max_length,
            truncation=True,
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            logits = model(**enc).logits
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
        return probs

    if target is None:
        target = int(np.argmax(predict_proba([text]), axis=-1)[0])

    explainer = LimeTextExplainer(class_names=label_names)
    return explainer.explain_instance(
        text,
        predict_proba,
        num_features=num_features,
        num_samples=num_samples,
        labels=[target],
    )
