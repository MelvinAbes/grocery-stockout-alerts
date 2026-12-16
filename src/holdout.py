"""Run the three alert methods on the reserved test week."""

import argparse
from datetime import timedelta
import json
from pathlib import Path
from time import perf_counter

import duckdb
import pandas as pd

from src.evaluation import save_checks
from src.features import audit_source, build_features, create_daily, load_training, scope_audit, select_scope
from src.ingest import fetch_parquet, require_checksum
from src.models import evaluate, sample_queue, scores
from src.settings import read_settings
from src.tracking import log_results


def validate_period(audit: dict, start, end, label: str) -> None:
    observed = (audit["first_day"], audit["last_day"], audit["observed_days"])
    expected = (start, end, (end - start) // timedelta(days=1) + 1)
    if observed != expected:
        raise ValueError(f"{label} has dates {observed}; expected {expected}.")


def run(config_path: Path, train_path: Path | None, eval_path: Path | None, skip_tracking=False) -> None:
    settings = read_settings(config_path)
    data, cfg = settings.dataset, settings.experiment
    if train_path is None:
        train_path = fetch_parquet(settings.raw, "train", data.revision, data.train_sha256)
    if eval_path is None:
        eval_path = fetch_parquet(settings.raw, "eval", data.revision, data.eval_sha256)

    started = perf_counter()
    require_checksum(train_path, data.train_sha256)
    require_checksum(eval_path, data.eval_sha256)
    with duckdb.connect(config={"threads": "4", "memory_limit": "4GB"}) as connection:
        load_training(connection, train_path)
        training_audit = audit_source(connection)
        validate_period(training_audit, data.train_start, data.train_end, "Training file")
        if training_audit["input_rows"] != data.train_rows:
            raise ValueError(f"Expected {data.train_rows:,} rows in the training file.")
        create_daily(connection, cfg)
        scope = select_scope(scope_audit(connection, cfg), cfg)

        load_training(connection, eval_path)
        test_audit = audit_source(connection)
        validate_period(test_audit, data.holdout_start, data.holdout_end, "Final test file")

        # Keep earlier rows available for the trailing averages for each test day.
        connection.read_parquet([str(train_path), str(eval_path)], union_by_name=True).create_view(
            "raw", replace=True,
        )
        frame = build_features(connection, *scope)
    train = frame.loc[frame.day.le(pd.Timestamp(data.train_end))]
    test = frame.loc[frame.day.ge(pd.Timestamp(data.holdout_start))]
    if train.empty or test.day.nunique() != test_audit["observed_days"]:
        raise ValueError("The selected pilot must have training data and candidates on every test date.")

    results, queues = [], []
    predictions = scores(train, test, cfg)
    for name, prediction in predictions.items():
        result, queue = evaluate(test, prediction, cfg)
        results.append({"model": name, **result})
        queues.append(queue.assign(model=name, fold=1))
    totals = pd.DataFrame(results)
    alerts = pd.concat(queues, ignore_index=True)
    sample = sample_queue(alerts, cfg.top_k)

    settings.output.mkdir(parents=True, exist_ok=True)
    totals.to_csv(settings.output / "holdout_summary.csv", index=False)
    alerts.drop(columns="fold").to_csv(settings.output / "holdout_alerts.csv", index=False)
    sample.to_csv(settings.output / "holdout_sample_alerts.csv", index=False)

    batch_seconds = perf_counter() - started
    files = save_checks(test.assign(**predictions).reset_index(drop=True), alerts, totals, settings, "holdout")
    files.update(configuration=config_path, totals=settings.output / "holdout_summary.csv",
                 sample=settings.output / "holdout_sample_alerts.csv")
    processing_seconds = perf_counter() - started
    run_ids = {} if skip_tracking else log_results(settings, totals, files, scope, "holdout")
    early = totals.set_index("model")["actionable_hits_per_100_alerts"]
    summary = {
        "training_through": data.train_end.isoformat(),
        "test_from": data.holdout_start.isoformat(),
        "test_through": data.holdout_end.isoformat(),
        "training_rows_in_pilot": len(train),
        "source_test_rows": test_audit["input_rows"],
        "test_candidates_in_pilot": len(test),
        "test_stores_in_pilot": int(test.store_id.nunique()),
        "city_id": scope[0],
        "first_category_id": scope[1],
        "morning_lift_vs_history_only": float(early["morning_logistic"] - early["historical_logistic"]),
        "morning_lift_vs_naive_rule": float(early["morning_logistic"] - early["historical_rule"]),
        "practical_gain_per_100_alerts": cfg.practical_gain_per_100_alerts,
        "local_batch_seconds": round(processing_seconds, 2),
        "replay_before_diagnostics_seconds": round(batch_seconds, 2),
        "mlflow_run_ids": run_ids,
        "train_sha256": data.train_sha256,
        "data_revision": data.revision,
        "eval_sha256": data.eval_sha256,
    }
    (settings.output / "holdout_run.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(f"Final test from {data.holdout_start} to {data.holdout_end}")
    print(totals[["model", "alerts", "precision_at_k", "actionable_hits_per_100_alerts"]]
          .round(4).to_string(index=False))
    print(f"Processed {len(test):,} candidates in {summary['local_batch_seconds']:.2f}s.")
    print(f"Results saved to {settings.output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--train", type=Path, help="Path to a downloaded copy of train.parquet")
    parser.add_argument("--eval", type=Path, help="Path to a downloaded copy of eval.parquet")
    parser.add_argument("--skip-tracking", action="store_true", help="Run without writing to MLflow")
    args = parser.parse_args()
    try:
        run(args.config, args.train, args.eval, args.skip_tracking)
    except (OSError, ValueError, RuntimeError, duckdb.Error) as exc:
        parser.exit(1, f"Final test: {exc}\n")


if __name__ == "__main__":
    main()

