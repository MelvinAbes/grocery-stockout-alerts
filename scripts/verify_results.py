"""Check the saved alerts against the hourly stock records after running python -m src."""

from pathlib import Path

import duckdb
import pandas as pd

KEYS = ["day", "store_id", "product_id"]
REPORT_TABLES = (
    "holdout_errors.csv",
    "holdout_example.csv",
    "holdout_paired.csv",
    "holdout_sample_alerts.csv",
    "holdout_summary.csv",
    "holdout_value.csv",
    "noon_list.csv",
    "sample_alerts.csv",
    "scope_audit.csv",
    "validation_budgets.csv",
    "validation_errors.csv",
    "validation_folds.csv",
    "validation_paired.csv",
    "validation_summary.csv",
    "validation_value.csv",
)


def report_tables(folder: Path) -> list[Path]:
    if not folder.is_dir():
        raise FileNotFoundError(f"Missing evidence folder: {folder}")
    paths = [folder / name for name in REPORT_TABLES]
    missing = [p.name for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing files in {folder}: {', '.join(missing)}")
    empty = [p.name for p in paths if p.stat().st_size == 0]
    if empty:
        raise ValueError(f"Empty files in {folder}: {', '.join(empty)}")
    return paths


def verify(phase, split):
    # Keep the original study dates, city and category even if config.yaml changes.
    alerts = pd.read_csv(f"outputs/{phase}_alerts.csv")
    staff = pd.read_csv(f"outputs/{phase}_noon_list.csv")
    with duckdb.connect() as db:
        data = db.execute(f"""
            SELECT store_id, product_id, dt AS day, hours_stock_status AS stock
            FROM 'data/raw/{split}.parquet'
            WHERE city_id = 0 AND first_category_id = 4 AND CAST(dt AS DATE) >= '2024-05-29'
        """).fetchdf()
    data.day = pd.to_datetime(data.day).dt.strftime("%Y-%m-%d")
    data = data.loc[[s[11] == 0 for s in data.stock]].copy()
    data["observed"] = [next((h for h in range(12, 18) if s[h] == 1), -1) for s in data.stock]
    expected = data.groupby(KEYS[:2]).size().clip(upper=5)
    if set(alerts.model) != {"historical_rule", "historical_logistic", "morning_logistic"}:
        raise ValueError(f"{phase} needs results for all three methods.")
    for model, chosen in alerts.groupby("model"):
        pd.testing.assert_series_equal(chosen.groupby(KEYS[:2]).size(), expected)
        matches = chosen.merge(data, on=KEYS, validate="one_to_one")
        if (len(matches) != len(chosen) or (matches.observed != matches.outcome_hour.fillna(-1)).any()
                or (matches.actionable != (matches.observed >= 13)).any()
                or (matches.event != (matches.observed >= 12)).any()):
            raise ValueError(f"Check the dates and hourly labels for {phase} / {model}.")
        if model == "morning_logistic":
            pd.testing.assert_frame_equal(staff, chosen[staff.columns].reset_index(drop=True))
        print(f"{phase} / {model}: {len(matches):,} alerts agree with the hourly records.")


def main():
    tables = report_tables(Path("evidence"))
    verify("validation", "train")
    verify("holdout", "eval")
    for path in tables:
        if path.name == "noon_list.csv":
            actual = pd.read_csv("outputs/holdout_noon_list.csv")
            actual = actual.loc[(actual.store_id == 0) & (actual.day == "2024-07-02")].reset_index(drop=True)
        else:
            actual = pd.read_csv(Path("outputs") / path.name)
        pd.testing.assert_frame_equal(pd.read_csv(path), actual, rtol=1e-8, atol=1e-10, obj=path.name)
    print(f"All {len(tables)} report tables match the saved evidence.")


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError, AssertionError) as exc:
        raise SystemExit(f"Verification failed: {exc}") from exc
