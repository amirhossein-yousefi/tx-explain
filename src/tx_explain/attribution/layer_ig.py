"""LayerIntegratedGradients attribution at the embedding layer.

Single-sample IG with pad-baseline. For batched gradient methods see
`tx_explain.attribution.captum_methods`.
"""
from __future__ import annotations

from typing import Optional

import torch
from captum.attr import LayerIntegratedGradients
from transformers import PreTrainedModel, PreTrainedTokenizerBase


def _embedding_layer(model: PreTrainedModel) -> torch.nn.Module:
    """Return the model's input embedding module (`get_input_embeddings()` for HF)."""
    return model.get_input_embeddings()


def layer_ig_explain(
    text: str,
    *,
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    target: Optional[int] = None,
    n_steps: int = 50,
    internal_batch_size: int = 32,
    max_length: int = 512,
    device: Optional[torch.device] = None,
) -> dict:
    """Attribute one input using LayerIntegratedGradients on the embedding layer.

    Returns `{tokens, attr (1-D numpy array), label (int), prob (float), delta (float)}`.
    """
    device = device or next(model.parameters()).device
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    enc = tokenizer(
        text,
        return_tensors="pt",
        max_length=max_length,
        truncation=True,
    ).to(device)
    input_ids = enc["input_ids"]
    attention_mask = enc["attention_mask"]

    with torch.no_grad():
        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
        probs = torch.softmax(logits, dim=-1)
        pred_label = int(logits.argmax(dim=-1).item())
        pred_prob = float(probs[0, pred_label].item())

    target_idx = pred_label if target is None else int(target)

    @torch.enable_grad()
    def forward_func(ids, mask):
        out = model(input_ids=ids, attention_mask=mask).logits
        return torch.softmax(out, dim=-1)[:, target_idx]

    baseline_ids = torch.full_like(input_ids, tokenizer.pad_token_id)
    baseline_mask = torch.zeros_like(attention_mask)

    lig = LayerIntegratedGradients(forward_func, _embedding_layer(model))
    attributions, delta = lig.attribute(
        inputs=(input_ids, attention_mask),
        baselines=(baseline_ids, baseline_mask),
        n_steps=n_steps,
        internal_batch_size=internal_batch_size,
        return_convergence_delta=True,
    )
    attr = attributions.sum(dim=-1).squeeze(0).detach().cpu()
    attr = attr / (attr.abs().max() + 1e-10)
    tokens = tokenizer.convert_ids_to_tokens(input_ids[0])
    return {
        "tokens": tokens,
        "attr": attr,
        "label": pred_label,
        "prob": pred_prob,
        "delta": float(delta.item()),
        "target": target_idx,
    }
