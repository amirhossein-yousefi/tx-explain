"""Batched Captum attribution for transformer classifiers.

Methods (string names accepted by `attribute_batch`):
- "saliency"        : Saliency on inputs_embeds
- "inputxgradient"  : InputXGradient on inputs_embeds
- "guidedbackprop"  : GuidedBackprop on inputs_embeds
- "deeplift"        : DeepLift on inputs_embeds (mask-baseline)
- "occlusion"       : Occlusion on input_ids (mask-baseline, sliding window)

Per-token attribution is the sum across embedding dim, normalized to [-1, 1].
"""
from __future__ import annotations

from contextlib import nullcontext
from typing import Optional

import pandas as pd
import torch
import tqdm
from captum.attr import DeepLift, GuidedBackprop, InputXGradient, Occlusion, Saliency
from torch.utils.data import DataLoader
from transformers import PreTrainedModel, PreTrainedTokenizerBase

GRADIENT_METHODS = {"saliency", "inputxgradient", "guidedbackprop", "deeplift"}
ALL_METHODS = GRADIENT_METHODS | {"occlusion"}


class _EmbProxy(torch.nn.Module):
    """Forward using inputs_embeds so attributions are taken w.r.t. embeddings."""

    def __init__(self, base_model: PreTrainedModel):
        super().__init__()
        self.base = base_model

    def forward(self, embeds: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.base(inputs_embeds=embeds, attention_mask=mask).logits


class ExplainerPool:
    """Bundle of Captum explainers wired to a single HF model."""

    def __init__(self, hf_model: PreTrainedModel, device: torch.device):
        self.model = hf_model.to(device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.device = device

        self.proxy = _EmbProxy(self.model).to(device)
        self.saliency = Saliency(self.proxy)
        self.inputxgrad = InputXGradient(self.proxy)
        self.guidedbp = GuidedBackprop(self.proxy)
        self.deeplift = DeepLift(self.proxy)
        self.occlusion = Occlusion(
            lambda ids, m: self.model(input_ids=ids, attention_mask=m).logits
        )

    @property
    def embedding_layer(self) -> torch.nn.Embedding:
        return self.model.get_input_embeddings()


def _collate_factory(tokenizer: PreTrainedTokenizerBase, max_length: int):
    def collate(batch_texts: list[str]):
        return tokenizer(
            batch_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        )

    return collate


def _predict(model: PreTrainedModel, encoded: dict[str, torch.Tensor]):
    with torch.no_grad():
        logits = model(**encoded).logits
        labels = logits.argmax(dim=-1)
        probs = torch.softmax(logits, dim=-1).gather(1, labels.unsqueeze(1)).squeeze(1)
    return logits, labels, probs


def attribute_batch(
    encoded_cpu: dict[str, torch.Tensor],
    *,
    expl: ExplainerPool,
    tokenizer: PreTrainedTokenizerBase,
    method: str = "saliency",
    target: Optional[torch.Tensor] = None,
    occlusion_stride: int = 4,
    occlusion_window: int = 8,
    perturbations_per_eval: int = 128,
    attr_microbatch_size: Optional[int] = None,
    attr_max_length: Optional[int] = None,
    use_autocast: bool = True,
    autocast_dtype: Optional[torch.dtype] = None,
) -> list[dict]:
    """Run an attribution method on one batch. Returns one dict per example.

    Each dict: `{tokens, attr (1-D tensor, normalized), label (int), prob (float)}`.

    If `target` is None, attributes the predicted class; otherwise the supplied
    class indices (shape `(B,)`).
    """
    method_l = method.lower()
    if method_l not in ALL_METHODS:
        raise ValueError(f"Unsupported method {method!r}. Choose from {sorted(ALL_METHODS)}")

    device = expl.device
    model = expl.model
    emb = expl.embedding_layer
    model_dtype = next(model.parameters()).dtype

    encoded = {k: v.to(device, non_blocking=(device.type == "cuda")) for k, v in encoded_cpu.items()}

    if attr_max_length is not None:
        for k in ("input_ids", "attention_mask", "token_type_ids"):
            if k in encoded and encoded[k].dim() == 2 and encoded[k].size(1) > attr_max_length:
                encoded[k] = encoded[k][:, :attr_max_length]

    batch_size = encoded["input_ids"].size(0)
    micro = attr_microbatch_size or batch_size

    if use_autocast and autocast_dtype is None and device.type == "cuda":
        try:
            autocast_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        except Exception:
            autocast_dtype = torch.float16

    def autocast_ctx():
        if use_autocast and device.type == "cuda" and autocast_dtype is not None:
            return torch.cuda.amp.autocast(dtype=autocast_dtype)
        return nullcontext()

    _, pred_labels, pred_probs = _predict(model, encoded)
    targets = target.to(device).long() if target is not None else pred_labels

    def baseline_ids_for(ids: torch.Tensor) -> torch.Tensor:
        fill = (
            tokenizer.mask_token_id
            if tokenizer.mask_token_id is not None
            else tokenizer.pad_token_id
        )
        return torch.full_like(ids, fill)

    def run_grad_micro(s: int, e: int) -> torch.Tensor:
        ids = encoded["input_ids"][s:e]
        mask = encoded["attention_mask"][s:e].detach()
        tgt = targets[s:e].detach()
        embeds = emb(ids).detach().clone().to(device=device, dtype=model_dtype).requires_grad_(True)
        with torch.enable_grad(), autocast_ctx():
            if method_l == "saliency":
                ta = expl.saliency.attribute(embeds, target=tgt, additional_forward_args=(mask,))
            elif method_l == "inputxgradient":
                ta = expl.inputxgrad.attribute(embeds, target=tgt, additional_forward_args=(mask,))
            elif method_l == "guidedbackprop":
                ta = expl.guidedbp.attribute(embeds, target=tgt, additional_forward_args=(mask,))
            else:  # deeplift
                baseline_embeds = (
                    emb(baseline_ids_for(ids)).detach().clone().to(device=device, dtype=model_dtype)
                )
                ta = expl.deeplift.attribute(
                    inputs=embeds,
                    baselines=baseline_embeds,
                    target=tgt,
                    additional_forward_args=(mask,),
                )
        return ta.sum(dim=-1)

    def run_occl_micro(s: int, e: int, window: int, stride: int, ppe: int) -> torch.Tensor:
        ids = encoded["input_ids"][s:e]
        mask = encoded["attention_mask"][s:e]
        baseline = baseline_ids_for(ids)
        with torch.no_grad(), autocast_ctx():
            return expl.occlusion.attribute(
                inputs=ids,
                baselines=baseline,
                sliding_window_shapes=(window,),
                strides=(stride,),
                target=targets[s:e].tolist(),
                additional_forward_args=(mask,),
                perturbations_per_eval=ppe,
                show_progress=False,
            )

    if method_l in GRADIENT_METHODS:
        cur_mb = micro
        while True:
            try:
                parts: list[torch.Tensor] = []
                for s in range(0, batch_size, cur_mb):
                    e = min(batch_size, s + cur_mb)
                    parts.append(run_grad_micro(s, e))
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                token_attr = torch.cat(parts, dim=0)
                break
            except RuntimeError as err:
                if "out of memory" not in str(err).lower() or cur_mb == 1:
                    raise
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                cur_mb = max(1, cur_mb // 2)
    else:  # occlusion
        stride = max(1, int(occlusion_stride))
        window = max(stride, int(occlusion_window))
        ppe = max(1, int(perturbations_per_eval))
        cur_mb = micro
        while True:
            try:
                parts = []
                for s in range(0, batch_size, cur_mb):
                    e = min(batch_size, s + cur_mb)
                    parts.append(run_occl_micro(s, e, window, stride, ppe))
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                token_attr = torch.cat(parts, dim=0)
                break
            except RuntimeError as err:
                if "out of memory" not in str(err).lower():
                    raise
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                if ppe > 1:
                    ppe = max(1, ppe // 2)
                elif cur_mb > 1:
                    cur_mb = max(1, cur_mb // 2)
                elif window > 1:
                    window = max(1, window // 2)
                    stride = min(stride, window)
                else:
                    raise

    seq_lens = encoded["attention_mask"].sum(dim=1)
    out: list[dict] = []
    ids = encoded["input_ids"]
    for i in range(ids.size(0)):
        L = int(seq_lens[i].item())
        toks = tokenizer.convert_ids_to_tokens(ids[i, :L].tolist())
        vals = token_attr[i, :L].float()
        vals = vals / (vals.abs().max() + 1e-10)
        out.append(
            {
                "tokens": toks,
                "attr": vals.detach().cpu(),
                "label": int(pred_labels[i].item()),
                "prob": float(pred_probs[i].item()),
            }
        )
    return out


def explain_dataframe(
    df: pd.DataFrame,
    *,
    text_col: str,
    expl: ExplainerPool,
    tokenizer: PreTrainedTokenizerBase,
    method: str = "saliency",
    batch_size: int = 16,
    num_workers: int = 0,
    max_length: Optional[int] = None,
    progress: bool = True,
    **kwargs,
) -> list[dict]:
    """Run `attribute_batch` over an entire dataframe column."""
    max_len = max_length or getattr(expl.model.config, "max_position_embeddings", 512)
    loader = DataLoader(
        df[text_col].tolist(),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=_collate_factory(tokenizer, max_len),
        num_workers=num_workers,
        persistent_workers=(num_workers > 0),
    )
    results: list[dict] = []
    bar = tqdm.tqdm(loader, desc=f"Explaining ({method})") if progress else loader
    for batch in bar:
        results.extend(
            attribute_batch(
                batch,
                expl=expl,
                tokenizer=tokenizer,
                method=method,
                attr_max_length=max_length,
                **kwargs,
            )
        )
    return results
