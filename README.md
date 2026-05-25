# tx-explain

Token-level interpretability for fine-tuned text classifiers. Train a transformer on a public dataset, then explain its predictions with Captum, LIME, and SHAP — with an inline HTML visualization that highlights the tokens driving each decision.

## What it does

- Fine-tunes any Hugging Face `AutoModelForSequenceClassification` (default: `distilbert-base-uncased` for AG News, `anferico/bert-for-patents` for the USPTO patent dataset).
- Computes per-token attributions with Captum (Saliency, InputXGradient, GuidedBackprop, DeepLift, Occlusion, LayerIntegratedGradients), LIME, and SHAP.
- Renders attributions as a colored HTML highlight (positive → green glow, negative → red).

## Installation

```bash
git clone https://github.com/amirhossein-yousefi/tx-explain.git
cd tx-explain
pip install -e .
# optional: pip install -e ".[mlflow,dev]"
```

Requires Python 3.10+, PyTorch 2.1+, and a GPU for non-trivial runs.

## Quickstart

```python
from tx_explain.config import ExperimentConfig
from tx_explain.train import fine_tune
from tx_explain.attribution import ExplainerPool, explain_dataframe
from tx_explain.visualize import highlight_to_html

best_dir = fine_tune(ExperimentConfig(dataset="agnews", num_train_epochs=1, max_train=2000))
# ...then load the checkpoint and run attribution (see notebooks/demo.ipynb).
```

A full walk-through is in [`notebooks/demo.ipynb`](notebooks/demo.ipynb).

## Supported datasets

| Name | HF path | Classes | Default base model |
| ---- | ------- | ------- | ------------------ |
| `agnews` | [`ag_news`](https://huggingface.co/datasets/ag_news) | 4 (World, Sports, Business, Sci/Tech) | `distilbert-base-uncased` |
| `patent` | [`ccdv/patent-classification`](https://huggingface.co/datasets/ccdv/patent-classification) (`abstract` config) | 9 (CPC sections) | `anferico/bert-for-patents` |

Adding a new dataset takes one file under `src/tx_explain/data/`. See [`agnews.py`](src/tx_explain/data/agnews.py) for the pattern: declare a `DatasetSpec`, write a `load()` that returns a `DatasetDict` with columns `(text, label)`, then call `register(SPEC, load)`.

## Supported attribution methods

| Method | Module | Granularity | Notes |
| ------ | ------ | ----------- | ----- |
| Saliency | `attribution.captum_methods` | Token | Fast, batched |
| InputXGradient | `attribution.captum_methods` | Token | Fast, batched |
| GuidedBackprop | `attribution.captum_methods` | Token | Fast, batched |
| DeepLift | `attribution.captum_methods` | Token | Batched; mask-token baseline |
| Occlusion | `attribution.captum_methods` | Token | Batched; sliding window |
| LayerIntegratedGradients | `attribution.layer_ig` | Token | Single sample; high fidelity |
| LIME | `attribution.lime_explainer` | Word | Model-agnostic surrogate |
| SHAP | `attribution.shap_explainer` | Subword | Via HF text-classification pipeline |

## CLI

After `pip install -e .`:

```bash
# Fine-tune
tx-explain-train --dataset agnews --epochs 3 --batch-size 16
tx-explain-train --dataset patent --epochs 5

# Attribute test samples and dump parquet + optional HTML
tx-explain-explain --dataset agnews \
    --model-dir runs/agnews/<TIMESTAMP>/best \
    --method saliency --n-samples 32 --export-html
```

## Project structure

```
src/tx_explain/
  config.py            # ExperimentConfig dataclass
  data/                # DatasetSpec + registry; one file per dataset
  model.py             # build_model_and_tokenizer
  train.py             # HF Trainer fine-tuning loop
  tracking.py          # optional MLflow wrapper (env-gated)
  attribution/         # Captum/LIME/SHAP/LayerIG methods
  visualize/           # HTML highlight + matplotlib bar plot
  scripts/             # CLI entrypoints (tx-explain-train, tx-explain-explain)
notebooks/demo.ipynb
tests/test_smoke.py
```

## Optional: MLflow tracking

Set `MLFLOW_TRACKING_URI` before running and metrics + artifacts will be logged automatically:

```bash
export MLFLOW_TRACKING_URI=file:./mlruns
tx-explain-train --dataset agnews --epochs 3
```

## Future work

- Multi-level attribution aggregation (across model versions / text granularities).
- PDF export of HTML highlights (e.g. via `reportlab` or `playwright`).
- More datasets: BIGPATENT, ContractNLI, SciDocs.

## License

MIT. See [LICENSE](LICENSE).

## Acknowledgements

- [Captum](https://captum.ai/) for the attribution engine.
- [LIME](https://github.com/marcotcr/lime) and [SHAP](https://github.com/shap/shap) for model-agnostic explanations.
- [Hugging Face](https://huggingface.co/) for `transformers`, `datasets`, and the [`ccdv/patent-classification`](https://huggingface.co/datasets/ccdv/patent-classification) corpus.
