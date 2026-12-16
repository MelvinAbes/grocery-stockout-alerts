"""Measure missed stockouts, compare stores and cost a small trial."""

import duckdb
import numpy as np
import pandas as pd

from src.features import KEYS
from src.models import MODELS, QUEUE_KEYS, rank_alerts

RATE = "actionable_hits_per_100_alerts"


def compare_stores(alerts, seed, draws=2000):
    """Resample stores in pairs. Each sampled store keeps all its dates and all three lists."""
    keys = ["city_id", "store_id"]
    groups = alerts.groupby(keys + ["model"])
    hits = groups.actionable.sum().unstack()[list(MODELS)]
    slots = groups.size().unstack()[list(MODELS)]
    if slots.isna().any().any() or slots.nunique(axis=1).ne(1).any():
        raise ValueError("Compare the same stores with the same number of checks.")
    sample = np.random.default_rng(seed).integers(len(hits), size=(draws, len(hits)))
    budgets = slots.iloc[:, 0].to_numpy()
    rows = []
    for other in MODELS[:2]:
        difference = (hits[MODELS[2]] - hits[other]).to_numpy()
        rates = 100 * difference[sample].sum(axis=1) / budgets[sample].sum(axis=1)
        low, high = np.quantile(rates, [0.025, 0.975])
        rows.append(dict(comparison=other, stores=len(hits), draws=draws,
                         gain_per_100=100 * difference.sum() / budgets.sum(),
                         lower_95=low, upper_95=high,
                         better=int((difference > 0).sum()), tied=int((difference == 0).sum()),
                         worse=int((difference < 0).sum())))
    return pd.DataFrame(rows)


def sales_groups(frame):
    """Compare products within each store and day using only completed days."""
    median = frame.groupby(QUEUE_KEYS).past_28_sales.transform("median")
    return np.select([frame.past_28_sales.isna(), frame.past_28_sales.le(median)],
                     ["unknown", "lower"], default="higher")


def error_tables(frame, alerts):
    """Count all eligible products, including the ones that did not make a list."""
    if frame.duplicated(KEYS).any():
        raise ValueError("Expected one prediction per store, product and date.")
    data = frame.assign(sales_group=sales_groups(frame))
    rows = []
    for model in MODELS:
        ranks = alerts.loc[alerts.model.eq(model), KEYS + ["rank"]].set_index(KEYS)["rank"]
        data[model + "_rank"] = data.set_index(KEYS).index.map(ranks).to_numpy()
        chosen = data[model + "_rank"].notna()
        if chosen.sum() != len(ranks):
            raise ValueError("An alert has no matching prediction.")
        for group, part in [("all", data), *data.groupby("sales_group")]:
            selected = chosen.loc[part.index]
            event = part.event.eq(1)
            early = part.actionable.astype(bool)
            rows.append(dict(model=model, sales_group=group, candidates=len(part),
                             alerts=selected.sum(), correct=(selected & event).sum(),
                             false_alerts=(selected & ~event).sum(), misses=(~selected & event).sum(),
                             true_negatives=(~selected & ~event).sum(), early_stockouts=early.sum(),
                             early_warnings=(selected & early).sum(),
                             early_recall=selected[early].mean(), precision=event[selected].mean()))
    return data, pd.DataFrame(rows)


def business_case(totals, *, checks=150, margin=6, stores=20, hours=2, hourly_rate=30,
                  computing=10, minutes=2, staff_rate=20):
    """Scenario in euros for a 30-day month, against the same number of rule-based checks."""
    rates = totals.set_index("model")[RATE]
    extra = (rates[MODELS[2]] - rates[MODELS[0]]) * checks / 100
    support = (hours * hourly_rate + computing) / stores
    rows = []
    for prevent in (0, 0.25, 0.5, 0.75):
        value = extra * prevent * margin
        rows.append(dict(checks=checks, extra_warnings=extra, prevent_share=prevent,
                         margin_per_prevented=margin, gross_eur=value,
                         support_eur=support, net_eur=value - support,
                         labour_per_check=minutes * staff_rate / 60,
                         break_even_share=support / (extra * margin) if extra * margin > 0 else None))
    return pd.DataFrame(rows)


def budget_check(data, limits=(3, 5, 7)):
    """Change only the length of the list, using validation predictions."""
    rows = []
    for model in MODELS:
        for limit in limits:
            chosen = rank_alerts(data[KEYS + ["actionable"]], data[model], limit)
            rows.append(dict(model=model, limit=limit, checks=len(chosen),
                             early_warnings=chosen.actionable.sum(),
                             early_per_100=100 * chosen.actionable.mean(),
                             early_recall=chosen.actionable.sum() / data.actionable.sum()
                             if data.actionable.any() else None))
    return pd.DataFrame(rows)


def save_checks(frame, alerts, totals, settings, phase):
    output = settings.output
    cfg = settings.experiment
    data, errors = error_tables(frame, alerts)
    # This file is for evaluation after the afternoon ends. Keep it separate from the staff list.
    with duckdb.connect() as db:
        db.from_df(data).write_parquet(str(output / f"{phase}_predictions.parquet"))
    staff = alerts.loc[alerts.model.eq(MODELS[2]), QUEUE_KEYS + ["rank", "product_id"]]
    staff.to_csv(output / f"{phase}_noon_list.csv", index=False)
    tables = {"errors": errors, "paired": compare_stores(alerts, cfg.random_seed),
              "value": business_case(totals, checks=cfg.top_k * 30)}
    if phase == "validation":
        tables["budgets"] = budget_check(data)
    else:
        last = data[data.day.eq(data.day.max())]
        store = last[last.store_id.eq(last.store_id.min())]
        tables["example"] = store.sort_values([MODELS[2], "product_id"], ascending=[False, True])[
            KEYS + ["sales_group", MODELS[2], MODELS[2] + "_rank", "outcome_hour", "actionable"]
        ]
    files = {}
    for key, table in tables.items():
        path = output / f"{phase}_{key}.csv"
        table.to_csv(path, index=False)
        files[key] = path
    return files
