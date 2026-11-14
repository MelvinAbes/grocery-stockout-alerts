"""Keep a local, queryable MLflow record of the Week 5 model runs."""

import json
from pathlib import Path
import subprocess

import pandas as pd

from src.settings import Settings


def git_revision() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL,
        ).strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        return "unversioned"


def log_results(settings: Settings, folds, totals, files: dict[str, Path], scope, digest: str) -> dict:
    try:
        import mlflow
    except ModuleNotFoundError as exc:
        raise RuntimeError("MLflow is required for tracking. Install requirements.txt.") from exc

    database = (settings.output / "mlflow.db").resolve()
    mlflow.set_tracking_uri(f"sqlite:///{database.as_posix()}")
    experiment = mlflow.set_experiment(settings.experiment.mlflow_experiment)
    revision = git_revision()
    run_ids = {}
    for total in totals.to_dict("records"):
        name = total["model"]
        with mlflow.start_run(run_name=name, experiment_id=experiment.experiment_id) as run:
            mlflow.set_tags({"data_sha256": digest, "git_revision": revision,
                             "data_revision": settings.dataset.revision, "phase": "week5-validation"})
            mlflow.log_params({
                "model": name, "city_id": scope[0], "first_category_id": scope[1],
                "score_hour": settings.experiment.score_hour, "top_k": settings.experiment.top_k,
                "seed": settings.experiment.random_seed, "folds": len(settings.experiment.fold_starts),
            })
            mlflow.log_metrics({key: float(value) for key, value in total.items()
                                if key != "model" and pd.notna(value)})
            model_folds = folds[folds["model"].eq(name)]
            fold_rows = json.loads(model_folds.to_json(orient="records", double_precision=15))
            mlflow.log_dict({"folds": fold_rows}, "validation_folds.json")
            for artifact in files.values():
                mlflow.log_artifact(str(artifact))
            run_ids[name] = run.info.run_id
    return run_ids
