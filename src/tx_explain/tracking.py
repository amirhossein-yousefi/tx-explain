"""Optional MLflow integration. Enabled when MLFLOW_TRACKING_URI is set."""
from __future__ import annotations

import os


def mlflow_enabled() -> bool:
    return bool(os.getenv("MLFLOW_TRACKING_URI"))


def maybe_init_mlflow(experiment_name: str | None = None) -> None:
    """If MLFLOW_TRACKING_URI is set, configure mlflow autolog. Otherwise no-op."""
    if not mlflow_enabled():
        return
    try:
        import mlflow  # type: ignore
    except ImportError:
        return
    if experiment_name:
        mlflow.set_experiment(experiment_name)
    mlflow.autolog()


def trainer_report_targets() -> list[str]:
    """What `Trainer.report_to` should be set to."""
    return ["mlflow"] if mlflow_enabled() else ["none"]
