"""Save a small record of each run alongside the full local MLflow experiment."""

import json
from pathlib import Path
import subprocess

import pandas as pd

from src.settings import Settings


def git_revision() -> str:
    def git(*args):
        return subprocess.check_output(["git", *args], text=True, stderr=subprocess.DEVNULL).strip()

    try:
        revision = git("rev-parse", "HEAD")
        dirty = git("status", "--porcelain", "--", "src", "config.yaml", "requirements.txt")
        return revision + ("-modified" if dirty else "")
    except (FileNotFoundError, subprocess.CalledProcessError):
        return "unversioned"


def log_results(settings: Settings, totals, files: dict[str, Path], scope, phase, folds=None) -> dict:
    try:
        import mlflow
    except ModuleNotFoundError as exc:
        raise RuntimeError("Install the packages in requirements.txt to log runs in MLflow.") from exc

    database = (settings.output / "mlflow.db").resolve()
    mlflow.set_tracking_uri(f"sqlite:///{database.as_posix()}")
    cfg, data = settings.experiment, settings.dataset
    experiment = mlflow.set_experiment(cfg.mlflow_experiment)
    tags = {"train_sha256": data.train_sha256, "git_revision": git_revision(),
            "data_revision": data.revision, "phase": phase}
    if phase == "holdout":
        tags["eval_sha256"] = data.eval_sha256
    records = []
    for total in totals.to_dict("records"):
        name = total["model"]
        params = dict(model=name, city_id=scope[0], first_category_id=scope[1],
                      score_hour=cfg.score_hour, top_k=cfg.top_k, seed=cfg.random_seed,
                      folds=len(cfg.fold_starts) if folds is not None else 1)
        metrics = {k: float(v) for k, v in total.items() if k != "model" and pd.notna(v)}
        with mlflow.start_run(run_name=f"{phase}-{name}", experiment_id=experiment.experiment_id) as run:
            mlflow.set_tags(tags)
            mlflow.log_params(params)
            mlflow.log_metrics(metrics)
            if folds is not None:
                rows = folds[folds.model.eq(name)].to_json(orient="records", double_precision=15)
                mlflow.log_dict({"folds": json.loads(rows)}, "validation_folds.json")
            for path in files.values():
                mlflow.log_artifact(str(path))
        saved = mlflow.get_run(run.info.run_id)
        records.append(dict(name=name, run_id=saved.info.run_id, status=saved.info.status,
                            tags=tags, parameters=params, metrics=saved.data.metrics,
                            artifacts=sorted(path.name for path in files.values())))
    path = settings.output / f"{phase}_runs.json"
    path.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    return {entry["name"]: entry["run_id"] for entry in records}
