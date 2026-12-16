"""Check the grocery data, compare stockout models and save the alerts."""

import argparse
from datetime import timedelta
import json
from pathlib import Path

import duckdb
import pandas as pd

from src.evaluation import save_checks
from src.features import audit_source, build_features, create_daily, load_training, scope_audit, select_scope
from src.ingest import fetch_parquet, require_checksum
from src.models import sample_queue, summarize, walk_forward
from src.settings import read_settings
from src.tracking import log_results


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, default=str, indent=2) + "\n", encoding="utf-8")


def run(config_path: Path, train_path: Path | None, audit_only: bool, skip_tracking: bool) -> None:
    settings = read_settings(config_path)
    data, cfg = settings.dataset, settings.experiment
    if train_path is None:
        train_path = fetch_parquet(settings.raw, "train", data.revision, data.train_sha256)
    digest = require_checksum(train_path, data.train_sha256)
    with duckdb.connect(config={"threads": "4", "memory_limit": "4GB"}) as connection:
        load_training(connection, train_path)
        audit = audit_source(connection)
        expected_days = (data.train_end - data.train_start) // timedelta(days=1) + 1
        if (audit["input_rows"], audit["first_day"], audit["last_day"], audit["observed_days"]) != (
            data.train_rows, data.train_start, data.train_end, expected_days,
        ):
            raise ValueError(f"The training file has unexpected dates or row counts: {audit}.")
        create_daily(connection, cfg)
        scopes = scope_audit(connection, cfg)
        settings.output.mkdir(parents=True, exist_ok=True)
        scopes.to_csv(settings.output / "scope_audit.csv", index=False)
        audit["train_sha256"] = digest
        audit["data_revision"] = data.revision
        audit["scope_selection_through"] = (cfg.fold_starts[0] - timedelta(days=1)).isoformat()
        write_json(settings.output / "data_audit.json", audit)
        scope = select_scope(scopes, cfg)
        audit["scope"] = {"city_id": scope[0], "first_category_id": scope[1]}
        write_json(settings.output / "data_audit.json", audit)
        if audit_only:
            print(f"Data checks finished. Using city {scope[0]}, first-level category {scope[1]}.")
            return
        frame = build_features(connection, *scope)

    predictions = []
    folds, queues = walk_forward(frame, cfg, predictions=predictions)
    totals = summarize(folds)
    files = {
        "audit": settings.output / "data_audit.json",
        "scopes": settings.output / "scope_audit.csv",
        "folds": settings.output / "validation_folds.csv",
        "totals": settings.output / "validation_summary.csv",
        "queue": settings.output / "sample_alerts.csv",
    }
    folds.to_csv(files["folds"], index=False)
    totals.to_csv(files["totals"], index=False)
    sample_queue(queues, cfg.top_k).to_csv(files["queue"], index=False)
    queues.to_csv(settings.output / "validation_alerts.csv", index=False)
    files.update(save_checks(pd.concat(predictions, ignore_index=True), queues, totals, settings, "validation"))
    files["configuration"] = config_path
    by_model = totals.set_index("model")
    metric = "actionable_hits_per_100_alerts"
    summary = {
        "phase": "validation",
        "scope": audit["scope"], "scope_rows_after_eligibility": len(frame),
        "held_out_dates": [data.holdout_start.isoformat(), data.holdout_end.isoformat()],
        "holdout_scored": False,
        "training_data_sha256": digest,
        "morning_lift_per_100_alerts": float(
            by_model.loc["morning_logistic", metric] - by_model.loc["historical_logistic", metric]
        ),
        "practical_gain_per_100_alerts": cfg.practical_gain_per_100_alerts,
        "mlflow_run_ids": {},
    }
    summary_path = settings.output / "run_summary.json"
    write_json(summary_path, summary)
    if not skip_tracking:
        summary["mlflow_run_ids"] = log_results(settings, totals, files, scope, "validation", folds)
        write_json(summary_path, summary)
    print(totals.round(4).to_string(index=False))
    print(f"Results saved to {settings.output}")
    if skip_tracking:
        print("This run skipped MLflow.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--train", type=Path, help="Path to a downloaded copy of the training Parquet file")
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--skip-tracking", action="store_true", help="Run without writing to MLflow")
    args = parser.parse_args()
    try:
        run(args.config, args.train, args.audit_only, args.skip_tracking)
    except (OSError, ValueError, RuntimeError, duckdb.Error) as exc:
        parser.exit(1, f"Validation: {exc}\n")


if __name__ == "__main__":
    main()
