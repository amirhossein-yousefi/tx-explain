"""Inline HTML token highlighter with a colored text-shadow glow."""
from __future__ import annotations

from typing import Sequence

import torch
from transformers import PreTrainedTokenizerBase


def highlight_to_html(
    tokens: Sequence[str],
    attributions: torch.Tensor | Sequence[float],
    tokenizer: PreTrainedTokenizerBase,
    window_size: int = 5,
    top_k: int = 3,
    min_alpha: float = 0.06,
    max_blur_em: float = 0.5,
) -> tuple[list[str], str]:
    """Render token-level attributions as an HTML fragment.

    Returns `(top_span_texts, html_string)`. Positive attribution → green glow,
    negative → red glow, intensity proportional to |attribution|. The top-`top_k`
    contiguous spans of `window_size` tokens get a dashed outline.
    """
    toks = list(tokens)
    n = len(toks)
    if n == 0:
        return [], ""

    attrs = torch.as_tensor(attributions, dtype=torch.float32).detach().cpu()

    if n <= window_size:
        top_indices = [0]
    else:
        window_scores = attrs.abs().unfold(0, window_size, 1).sum(-1)
        k = min(top_k, window_scores.numel())
        _, top_starts = torch.topk(window_scores, k=k)
        top_indices = sorted(top_starts.tolist())

    top_intervals = [(s, min(s + window_size, n)) for s in top_indices]
    span_texts = [tokenizer.convert_tokens_to_string(toks[s:e]).strip() for s, e in top_intervals]

    max_abs = float(attrs.abs().max().item())
    norm = (attrs.abs() / max_abs).clamp(0, 1) if max_abs > 0 else torch.zeros_like(attrs)

    def in_top(i: int) -> bool:
        return any(s <= i < e for s, e in top_intervals)

    parts: list[str] = [
        '<div style="font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto;'
        ' line-height:1.8;">'
    ]
    for i, (tok, a, a_norm) in enumerate(zip(toks, attrs.tolist(), norm.tolist())):
        if max_abs == 0.0:
            rgb = (128, 128, 128)
            alpha = 0.0
            blur_em = 0.1
        else:
            rgb = (0, 128, 0) if a >= 0 else (220, 20, 60)
            alpha = max(min_alpha, a_norm)
            blur_em = a_norm * max_blur_em
        r, g, b = rgb
        shadow = f"0 0 {blur_em:.3f}em rgba({r},{g},{b},{alpha:.3f})"
        outline = "outline: 1px dashed #333; outline-offset: 1px;" if in_top(i) else ""
        safe = tok.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        style = (
            f"text-shadow:{shadow}; {outline}"
            "white-space:pre; display:inline-block; margin:1px 2px; padding:0 1px;"
        )
        parts.append(f"<span title='attr={a:.6f}' style=\"{style}\">{safe}</span>")
    parts.append("</div>")
    return span_texts, "".join(parts)


def save_html(html: str, path: str, title: str = "Attribution") -> None:
    """Wrap `html` in a minimal full HTML document and write to `path`."""
    doc = (
        "<!doctype html><html><head><meta charset='utf-8'>"
        f"<title>{title}</title></head><body>{html}</body></html>"
    )
    with open(path, "w", encoding="utf-8") as f:
        f.write(doc)
