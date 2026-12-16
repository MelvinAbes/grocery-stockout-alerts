from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import duckdb
import pandas as pd
from pandas.testing import assert_frame_equal

from src.features import (
    HISTORICAL, KEYS, MORNING, audit_source, build_features, create_daily, load_training,
    scope_audit, select_scope,
)
from src.ingest import require_checksum, sha256
from src.models import evaluate, rank_alerts, sample_queue, summarize, walk_forward
from src.settings import read_settings

CONFIG = Path(__file__).resolve().parents[1] / "config.yaml"


class GroceryPipelineTests(unittest.TestCase):
    def setUp(self):
        self.cfg = read_settings(CONFIG).experiment
        self.connection = duckdb.connect()
        self.addCleanup(self.connection.close)
        self.connection.execute("""
            CREATE TABLE raw (
                city_id INTEGER, store_id INTEGER, first_category_id INTEGER,
                product_id INTEGER, dt VARCHAR, hours_sale DOUBLE[],
                hours_stock_status INTEGER[], holiday_flag INTEGER,
                stock_hour6_22_cnt INTEGER, sale_amount DOUBLE
            )
        """)

    def add_row(self, day, product=10, store=1, first_stockout=None, morning=None,
                excluded=False, city=0, category=5):
        sales = [0.0] * 24
        flags = [0] * 24
        sales[7] = float(product) / 10 if morning is None else morning
        sales[11] = 0.5
        if excluded:
            flags[11] = 1
        if first_stockout is not None:
            flags[first_stockout] = 1
        self.connection.execute(
            "INSERT INTO raw VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [city, store, category, product, str(day), sales, flags, 0, sum(flags[6:22]), sum(sales)],
        )

    def test_source_audit_and_checksum(self):
        self.add_row("2024-03-28")
        with TemporaryDirectory() as directory:
            output = Path(directory) / "train.parquet"
            self.connection.table("raw").write_parquet(str(output))
            digest = sha256(output)
            self.assertEqual(require_checksum(output, digest), digest)
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                require_checksum(output, "bad")
            with duckdb.connect() as reader:
                load_training(reader, output)
                summary = audit_source(reader)
            self.assertEqual(summary["input_rows"], 1)
            self.assertEqual(summary["daytime_stock_count_disagreements"], 0)

    def test_source_audit_rejects_invalid_flags_and_duplicate_keys(self):
        self.add_row("2024-03-28")
        self.add_row("2024-03-28")
        with self.assertRaisesRegex(ValueError, "duplicate_keys"):
            audit_source(self.connection)
        self.connection.execute("DELETE FROM raw")
        self.add_row("2024-03-28")
        self.connection.execute("UPDATE raw SET hours_stock_status = list_resize([2], 24, 0)")
        with self.assertRaisesRegex(ValueError, "invalid_stock_vectors"):
            audit_source(self.connection)

    def test_missing_hour_or_column_stops_the_run(self):
        self.add_row("2024-03-28")
        self.connection.execute("UPDATE raw SET hours_sale = hours_sale[1:23]")
        with self.assertRaisesRegex(ValueError, "invalid_sales_vectors"):
            audit_source(self.connection)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "missing.parquet"
            self.connection.sql("SELECT * EXCLUDE(hours_sale) FROM raw").write_parquet(str(path))
            with duckdb.connect() as reader:
                with self.assertRaisesRegex(ValueError, "Missing columns: hours_sale"):
                    load_training(reader, path)

    def test_labels_respect_noon_cutoff_and_lead(self):
        for pid, hour, excluded in [(10, 12, False), (11, 13, False), (12, 17, False),
                                     (13, 18, False), (14, 13, True)]:
            self.add_row("2024-03-28", product=pid, first_stockout=hour, excluded=excluded)
        create_daily(self.connection, self.cfg)
        rows = self.connection.execute(
            "SELECT product_id, event, outcome_hour, actionable FROM daily ORDER BY product_id"
        ).fetchall()
        self.assertEqual(rows, [(10, 1, 12, False), (11, 1, 13, True), (12, 1, 17, True),
                                (13, 0, None, False), (14, None, None, False)])

    def test_mutating_scoring_day_afternoon_leaves_noon_features_unchanged(self):
        self.add_row("2024-03-28", first_stockout=14)
        self.add_row("2024-03-30", first_stockout=13)
        self.add_row("2024-04-03")
        create_daily(self.connection, self.cfg)
        before = build_features(self.connection, 0, 5)
        self.connection.execute("""
            UPDATE raw SET hours_sale = list_concat(hours_sale[1:12], [90], hours_sale[14:24]),
                hours_stock_status = list_concat(hours_stock_status[1:12], [1], hours_stock_status[14:24])
            WHERE dt = '2024-03-30'
        """)
        after = build_features(self.connection, 0, 5)
        march_30 = before.day.eq(pd.Timestamp("2024-03-30"))
        assert_frame_equal(before.loc[march_30, KEYS + HISTORICAL + MORNING],
                           after.loc[march_30, KEYS + HISTORICAL + MORNING])
        self.assertEqual(before.loc[march_30, "outcome_hour"].item(), 13)
        self.assertEqual(after.loc[march_30, "outcome_hour"].item(), 12)
        self.assertGreater(after.iloc[-1].past_7_sales, before.iloc[-1].past_7_sales)
        self.assertEqual(before.iloc[1].past_28_eligible_days, 1)

    def test_scope_selection_ignores_validation_dates(self):
        eligible_cfg = replace(self.cfg, minimum_scope_stores=1,
                               minimum_scope_qualified_store_days=1, minimum_scope_events=1,
                               minimum_scope_actionable_events=1,
                               minimum_scope_eligible_per_store_day=1)
        self.add_row(self.cfg.fold_starts[0] - timedelta(days=1), first_stockout=13)
        self.add_row(self.cfg.fold_starts[0], city=9, category=3, first_stockout=13)
        create_daily(self.connection, eligible_cfg)
        self.assertEqual(select_scope(scope_audit(self.connection, eligible_cfg), eligible_cfg), (0, 5))

    def test_ranking_budget_ties_and_early_warning_metric(self):
        date_series = pd.Timestamp("2024-06-20")
        frame = pd.DataFrame({
            "day": [date_series] * 5, "city_id": [0] * 5, "store_id": [1, 1, 1, 2, 2],
            "product_id": [6, 4, 7, 9, 8], "event": [1, 1, 0, 0, 1],
            "outcome_hour": [12, 14, None, None, 16], "actionable": [False, True, False, False, True],
        })
        risk = [0.8, 0.8, 0.2, 0.9, 0.6]
        cfg = replace(self.cfg, top_k=1)
        ranked = rank_alerts(frame, risk, 1)
        self.assertEqual(ranked.product_id.tolist(), [4, 9])
        metrics, _ = evaluate(frame, risk, cfg)
        self.assertEqual(metrics["alerts"], 2)
        self.assertEqual(metrics["actionable_hits_per_100_alerts"], 50.0)
        self.assertEqual(metrics["mean_warning_hours_for_hits"], 2.0)

    def test_walk_forward_runs_all_three_models_on_the_same_candidates(self):
        cfg = replace(self.cfg, fold_starts=(date(2024, 4, 6), date(2024, 4, 9)), fold_days=3)
        for offset in range(16):
            for product in range(10, 18):
                event = (product + offset) % 4 == 0
                self.add_row(date(2024, 3, 28) + timedelta(days=offset), product=product,
                             first_stockout=14 if event else None, morning=2.0 if event else 0.1)
        create_daily(self.connection, cfg)
        frame = build_features(self.connection, 0, 5)
        folds, queues = walk_forward(frame, cfg)
        self.assertEqual(len(folds), 6)
        self.assertTrue((folds.train_through < folds.validation_start).all())
        self.assertEqual(summarize(folds).alerts.tolist(), [30, 30, 30])
        self.assertEqual(len(sample_queue(queues, cfg.top_k)), 15)


if __name__ == "__main__":
    unittest.main()
