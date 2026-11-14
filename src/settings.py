from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import yaml


@dataclass(frozen=True)
class Dataset:
    revision: str
    train_sha256: str
    eval_sha256: str
    train_start: date
    train_end: date
    train_rows: int
    holdout_start: date
    holdout_end: date


@dataclass(frozen=True)
class Experiment:
    operating_start_hour: int
    score_hour: int
    horizon_end_hour: int
    actionable_lead_hours: int
    top_k: int
    random_seed: int
    fold_starts: tuple[date, ...]
    fold_days: int
    minimum_scope_stores: int
    minimum_scope_qualified_store_days: int
    minimum_scope_events: int
    minimum_scope_actionable_events: int
    minimum_scope_eligible_per_store_day: int
    smoothing_days: int
    practical_gain_per_100_alerts: float
    mlflow_experiment: str


@dataclass(frozen=True)
class Settings:
    dataset: Dataset
    experiment: Experiment
    raw: Path
    output: Path


def read_settings(path: Path) -> Settings:
    content = yaml.safe_load(path.read_text())
    dataset = Dataset(**{
        key: date.fromisoformat(value) if key.endswith(("_start", "_end")) else value
        for key, value in content["dataset"].items()
    })
    experiment_content = content["experiment"]
    experiment = Experiment(**{
        **experiment_content,
        "fold_starts": tuple(date.fromisoformat(x) for x in experiment_content["fold_starts"]),
    })
    hours = (experiment.operating_start_hour, experiment.score_hour, experiment.horizon_end_hour)
    if not 0 <= hours[0] < hours[1] - 2 < hours[2] - 2 <= 22:
        raise ValueError("Operating and target hours must allow at least three morning hours.")
    if not 1 <= experiment.actionable_lead_hours < hours[2] - hours[1]:
        raise ValueError("Actionable lead must fit inside the afternoon horizon.")
    if experiment.top_k < 1 or experiment.fold_days < 1 or experiment.smoothing_days < 1:
        raise ValueError("Alert budget, fold length and prior weight must be positive.")
    starts = experiment.fold_starts
    if not starts or any(b < a + timedelta(days=experiment.fold_days) for a, b in zip(starts, starts[1:])):
        raise ValueError("Validation folds must be ordered and non-overlapping.")
    if not dataset.train_start < starts[0] <= starts[-1] <= dataset.train_end:
        raise ValueError("Validation folds must start within the training period.")
    if starts[-1] + timedelta(days=experiment.fold_days - 1) > dataset.train_end:
        raise ValueError("Validation must end within the training period.")
    if not dataset.train_end < dataset.holdout_start <= dataset.holdout_end:
        raise ValueError("The final holdout must follow all development dates.")
    return Settings(dataset, experiment, path.parent / content["paths"]["raw"],
                    path.parent / content["paths"]["output"])
