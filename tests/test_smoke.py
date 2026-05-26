"""End-to-end smoke test: load tiny AG News slice, train one step, attribute.

Slow-ish (downloads a small base model + tokenizer + a tiny dataset slice).
Skips automatically if `torch`/`transformers` are unavailable.
"""
from __future__ import annotations

import os

import pytest

# Force CPU before importing torch/transformers — keeps the smoke test
# deterministic and lets it run on machines with a saturated GPU.
os.environ["CUDA_VISIBLE_DEVICES"] = ""

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
datasets = pytest.importorskip("datasets")


def test_saliency_smoke(tmp_path):
    from tx_explain.attribution import ExplainerPool, explain_dataframe
    from tx_explain.config import ExperimentConfig
    from tx_explain.data import load as load_dataset
    from tx_explain.train import fine_tune
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    import pandas as pd

    cfg = ExperimentConfig(
        dataset="agnews",
        model_name="hf-internal-testing/tiny-bert",  # CPU-friendly
        num_train_epochs=1,
        max_train=32,
        max_eval=16,
        batch_size=4,
        eval_batch_size=8,
        max_length=64,
        output_dir=str(tmp_path / "runs"),
    )
    best_dir = fine_tune(cfg)

    spec, ds = load_dataset("agnews", max_train=32)
    df = pd.DataFrame({spec.text_col: ds["test"][:4][spec.text_col]})

    device = torch.device("cpu")
    tokenizer = AutoTokenizer.from_pretrained(best_dir)
    model = AutoModelForSequenceClassification.from_pretrained(best_dir).to(device).eval()
    expl = ExplainerPool(model, device)

    results = explain_dataframe(
        df,
        text_col=spec.text_col,
        expl=expl,
        tokenizer=tokenizer,
        method="saliency",
        batch_size=2,
        max_length=64,
        progress=False,
    )

    assert len(results) == 4
    for r in results:
        assert len(r["tokens"]) == r["attr"].shape[0]
        assert 0 <= r["label"] < spec.num_labels
        assert 0.0 <= r["prob"] <= 1.0
