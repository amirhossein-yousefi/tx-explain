"""CLI entrypoint: run attribution on samples from a registered dataset.

Outputs a parquet with one row per example (tokens, attr, label, prob, ...).
Optionally writes per-example HTML files.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from tx_explain.attribution import (
    ALL_METHODS,
    ExplainerPool,
    explain_dataframe,
    layer_ig_explain,
)
from tx_explain.data import available, get_spec, load as load_dataset
from tx_explain.visualize import highlight_to_html, save_html


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run attribution on a registered dataset.")
    p.add_argument("--model-dir", required=True, help="Path to a fine-tuned checkpoint.")
    p.add_argument("--dataset", choices=available(), default="agnews")
    p.add_argument("--split", default="test", choices=["train", "validation", "test"])
    p.add_argument(
        "--method",
        default="saliency",
        choices=sorted(ALL_METHODS | {"layer_ig"}),
        help="Attribution method. 'layer_ig' uses single-sample LayerIntegratedGradients.",
    )
    p.add_argument("--n-samples", type=int, default=16)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-length", type=int, default=512)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", default="attribution_reports")
    p.add_argument("--export-html", action="store_true",
                   help="Also dump one HTML file per example.")
    p.add_argument("--ig-steps", type=int, default=50, help="n_steps for layer_ig.")
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    spec = get_spec(args.dataset)
    _, ds = load_dataset(args.dataset, random_state=args.seed)
    split = ds[args.split].select(range(min(args.n_samples, len(ds[args.split]))))
    df = pd.DataFrame({spec.text_col: split[spec.text_col], spec.label_col: split[spec.label_col]})

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_dir).to(device).eval()

    if args.method == "layer_ig":
        results = [
            layer_ig_explain(
                text,
                model=model,
                tokenizer=tokenizer,
                n_steps=args.ig_steps,
                max_length=args.max_length,
                device=device,
            )
            for text in df[spec.text_col].tolist()
        ]
    else:
        expl = ExplainerPool(model, device)
        results = explain_dataframe(
            df,
            text_col=spec.text_col,
            expl=expl,
            tokenizer=tokenizer,
            method=args.method,
            batch_size=args.batch_size,
            max_length=args.max_length,
            progress=True,
        )

    # Persist parquet. Token lists / tensors become object/numpy columns.
    out_rows = []
    for i, (r, gold) in enumerate(zip(results, df[spec.label_col].tolist())):
        attr = r["attr"].tolist() if hasattr(r["attr"], "tolist") else list(r["attr"])
        out_rows.append({
            "idx": i,
            "tokens": r["tokens"],
            "attr": attr,
            "predicted_label": r["label"],
            "predicted_label_name": spec.label_names[r["label"]],
            "predicted_prob": r["prob"],
            "gold_label": int(gold),
            "gold_label_name": spec.label_names[int(gold)],
        })
    out_df = pd.DataFrame(out_rows)
    parquet_path = out_dir / f"{args.dataset}_{args.split}_{args.method}.parquet"
    out_df.to_parquet(parquet_path, index=False)
    print(f"Saved {len(out_df)} attributions to {parquet_path}")

    if args.export_html:
        html_dir = out_dir / f"{args.dataset}_{args.split}_{args.method}_html"
        html_dir.mkdir(exist_ok=True)
        for i, r in enumerate(results):
            _, html = highlight_to_html(r["tokens"], r["attr"], tokenizer)
            save_html(
                html,
                str(html_dir / f"{i:04d}.html"),
                title=f"{args.dataset} {args.method} #{i}",
            )
        print(f"Wrote HTML files to {html_dir}")


if __name__ == "__main__":
    main()
