"""Compare models on later weeks and rank alerts for each store."""

from datetime import timedelta

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src.features import HISTORICAL, KEYS, MORNING
from src.settings import Experiment

QUEUE_KEYS = ["day", "city_id", "store_id"]
MODELS = ("historical_rule", "historical_logistic", "morning_logistic")


def score_sets(train: pd.DataFrame, frames: list[pd.DataFrame], cfg: Experiment) -> list[dict]:
    """Fit once, then score each requested set with the same fitted parameters."""
    if train["event"].nunique() != 2:
        raise ValueError("Training for each week needs examples with and without stockouts.")
    prior = train.event.mean()
    predictions = []
    for frame in frames:
        # Give the training average the weight of five days when history is short.
        history_risk = (
            (frame.past_28_events + cfg.smoothing_days * prior)
            / (frame.past_28_eligible_days + cfg.smoothing_days)
        ).to_numpy()
        predictions.append({MODELS[0]: history_risk})
    for name, features in ((MODELS[1], HISTORICAL), (MODELS[2], HISTORICAL + MORNING)):
        model = make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
            StandardScaler(),
            LogisticRegression(max_iter=1000, random_state=cfg.random_seed),
        )
        with threadpool_limits(limits=2, user_api="blas"):
            model.fit(train[features], train.event)
            for frame, result in zip(frames, predictions, strict=True):
                result[name] = model.predict_proba(frame[features])[:, 1]
    return predictions


def scores(train: pd.DataFrame, validation: pd.DataFrame, cfg: Experiment) -> dict:
    return score_sets(train, [validation], cfg)[0]


def rank_alerts(frame: pd.DataFrame, score, top_k: int) -> pd.DataFrame:
    ranked = frame.assign(risk_score=score).sort_values(
        QUEUE_KEYS + ["risk_score", "product_id"],
        ascending=[True, True, True, False, True],
    )
    ranked["rank"] = ranked.groupby(QUEUE_KEYS, sort=False).cumcount() + 1
    return ranked.loc[ranked["rank"].le(top_k)].copy()


def evaluate(validation: pd.DataFrame, predictions, cfg: Experiment) -> tuple[dict, pd.DataFrame]:
    observed = validation[KEYS + ["event", "outcome_hour", "actionable"]].copy()
    alerts = rank_alerts(observed, predictions, cfg.top_k)
    outcomes = int(observed.event.sum())
    actionable = int(observed.actionable.sum())
    hits = int(alerts.event.sum())
    lead_hits = int(alerts.actionable.sum())
    mean_lead = (alerts.loc[alerts.event.eq(1), "outcome_hour"] - cfg.score_hour).mean()
    metrics = {
        "candidates": len(observed), "store_days": alerts.groupby(QUEUE_KEYS).ngroups,
        "alerts": len(alerts), "stockouts": outcomes, "actionable_stockouts": actionable,
        "hits": hits, "actionable_hits": lead_hits, "precision_at_k": hits / len(alerts),
        "recall_at_k": hits / outcomes if outcomes else None,
        "actionable_recall_at_k": lead_hits / actionable if actionable else None,
        "actionable_hits_per_100_alerts": lead_hits / len(alerts) * 100,
        "mean_warning_hours_for_hits": float(mean_lead) if hits else None,
        "average_precision": float(average_precision_score(observed.event, predictions))
            if outcomes else None,
        "brier_score": float(brier_score_loss(observed.event, predictions)),
    }
    return metrics, alerts


def walk_forward(frame: pd.DataFrame, cfg: Experiment, *, predictions=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    frame = frame.assign(day=pd.to_datetime(frame.day))
    metrics, queues = [], []
    for index, start in enumerate(cfg.fold_starts, 1):
        end = start + timedelta(days=cfg.fold_days)
        train = frame[frame.day.lt(pd.Timestamp(start))]
        validation = frame[frame.day.ge(pd.Timestamp(start)) & frame.day.lt(pd.Timestamp(end))]
        if validation.day.nunique() != cfg.fold_days:
            raise ValueError(f"Fold {index} requires {cfg.fold_days} consecutive validation days.")
        tests, fitted = score_sets(train, [validation, train], cfg)
        if predictions is not None:
            predictions.append(validation.assign(fold=index, **tests))
        for name, prediction in tests.items():
            result, queue = evaluate(validation, prediction, cfg)
            metadata = dict(model=name, fold=index, train_through=train.day.max().date().isoformat(),
                            validation_start=start.isoformat(),
                            validation_end=(end - timedelta(days=1)).isoformat(),
                            train_rows=len(train))
            training_alerts = rank_alerts(train[KEYS + ["event", "actionable"]], fitted[name], cfg.top_k)
            train_rate = 100 * training_alerts.actionable.mean()
            metrics.append({
                **metadata, **result, "train_early_per_100": train_rate,
                "train_precision": training_alerts.event.mean(),
                "train_minus_validation": train_rate - result["actionable_hits_per_100_alerts"],
            })
            queues.append(queue.assign(model=name, fold=index))
    return pd.DataFrame(metrics), pd.concat(queues, ignore_index=True)


def summarize(folds: pd.DataFrame) -> pd.DataFrame:
    counts = folds.groupby("model", sort=False)[
        ["alerts", "hits", "actionable_hits", "stockouts", "actionable_stockouts"]
    ].sum()
    counts["precision_at_k"] = counts.hits / counts.alerts
    counts["recall_at_k"] = counts.hits / counts.stockouts.replace(0, np.nan)
    counts["actionable_recall_at_k"] = (
        counts.actionable_hits / counts.actionable_stockouts.replace(0, np.nan)
    )
    counts["actionable_hits_per_100_alerts"] = counts.actionable_hits / counts.alerts * 100
    return counts.reset_index()


def sample_queue(queues: pd.DataFrame, top_k: int) -> pd.DataFrame:
    latest = queues.loc[queues.fold.eq(queues.fold.max())]
    latest = latest.loc[latest.day.eq(latest.day.max())]
    slots = latest.groupby(["city_id", "store_id", "model"]).size().groupby(level=[0, 1]).min()
    selected = slots.loc[slots.eq(top_k)]
    city, store = (selected if not selected.empty else slots).index[0]
    rows = latest.loc[latest.city_id.eq(city) & latest.store_id.eq(store)].copy()
    rows["first_recorded_oos_hour"] = rows.outcome_hour.astype("Int64")
    return rows[["day", "city_id", "store_id", "product_id", "model", "rank", "risk_score",
                 "first_recorded_oos_hour", "event", "actionable"]]
