"""Time-ordered development experiments and ranked grocery alerts."""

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


def scores(train: pd.DataFrame, validation: pd.DataFrame, cfg: Experiment) -> dict:
    if train["event"].nunique() != 2:
        raise ValueError("Both event classes must be present in training before every fold.")
    prior = train.event.mean()
    # The fold's training prevalence supplies a fallback for sparse product history.
    history_risk = (
        (validation.past_28_events + cfg.smoothing_days * prior)
        / (validation.past_28_eligible_days + cfg.smoothing_days)
    ).to_numpy()
    predictions = {MODELS[0]: history_risk}
    for name, features in ((MODELS[1], HISTORICAL), (MODELS[2], HISTORICAL + MORNING)):
        model = make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
            StandardScaler(),
            LogisticRegression(max_iter=1000, random_state=cfg.random_seed),
        )
        with threadpool_limits(limits=2, user_api="blas"):
            model.fit(train[features], train.event)
            predictions[name] = model.predict_proba(validation[features])[:, 1]
    return predictions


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


def walk_forward(frame: pd.DataFrame, cfg: Experiment) -> tuple[pd.DataFrame, pd.DataFrame]:
    frame = frame.assign(day=pd.to_datetime(frame.day))
    metrics, queues = [], []
    for index, start in enumerate(cfg.fold_starts, 1):
        end = start + timedelta(days=cfg.fold_days)
        train = frame[frame.day.lt(pd.Timestamp(start))]
        validation = frame[frame.day.ge(pd.Timestamp(start)) & frame.day.lt(pd.Timestamp(end))]
        if validation.day.nunique() != cfg.fold_days:
            raise ValueError(f"Fold {index} requires {cfg.fold_days} consecutive validation days.")
        for name, prediction in scores(train, validation, cfg).items():
            result, queue = evaluate(validation, prediction, cfg)
            metadata = dict(model=name, fold=index, train_through=train.day.max().date().isoformat(),
                            validation_start=start.isoformat(),
                            validation_end=(end - timedelta(days=1)).isoformat(),
                            train_rows=len(train))
            metrics.append({**metadata, **result})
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
