from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import duckdb
import numpy as np
import pandas as pd

from scripts.verify_results import REPORT_TABLES, report_tables
from src.evaluation import (MODELS, RATE, budget_check, business_case, compare_stores,
                            error_tables, sales_groups, save_checks)
from src.holdout import validate_period
from src.models import rank_alerts
from src.settings import Settings, read_settings


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame(dict(
            city_id=[1] * 6, store_id=[1, 1, 1, 2, 2, 2],
            product_id=[1, 2, 3] * 2, day=[date(2024, 7, 2)] * 6,
            past_28_sales=[1, 2, 9, 20, 21, 22], event=[1, 0, 0, 0, 1, 1],
            outcome_hour=[13, None, None, None, 12, 14],
            actionable=[True, False, False, False, False, True],
        ))
        self.frame[MODELS[0]] = [0.2, 0.9, 0.1, 0.4, 0.8, 0.2]
        self.frame[MODELS[1]] = self.frame[MODELS[0]]
        self.frame[MODELS[2]] = [0.8, 0.2, 0.1, 0.7, 0.4, 0.3]
        self.alerts = pd.concat([rank_alerts(self.frame, self.frame[m], 1).assign(model=m)
                                 for m in MODELS], ignore_index=True)
        self.totals = pd.DataFrame({"model": MODELS, RATE: [0., 0., 50.]})

    def test_sales_groups_compare_within_store_and_keep_unknowns(self):
        self.assertEqual(list(sales_groups(self.frame)), ["lower", "lower", "higher"] * 2)
        self.frame.loc[3, "past_28_sales"] = np.nan
        self.assertEqual(sales_groups(self.frame)[3], "unknown")

    def test_every_candidate_has_one_outcome_per_model(self):
        data, errors = error_tables(self.frame, self.alerts)
        self.assertEqual(len(data), 6)
        total = errors[errors.sales_group.eq("all")].set_index("model")
        self.assertEqual(total.loc[MODELS[2], ["correct", "false_alerts", "misses",
                                               "true_negatives"]].tolist(), [1, 1, 2, 2])
        self.assertEqual(total.loc[MODELS[0], "early_warnings"], 0)
        self.assertEqual(total.loc[MODELS[2], "early_recall"], 0.5)

    def test_paired_resampling_and_unequal_budget(self):
        table = compare_stores(self.alerts, 42, draws=100)
        self.assertEqual(table.gain_per_100.tolist(), [50., 50.])
        pd.testing.assert_frame_equal(table, compare_stores(self.alerts, 42, draws=100))
        with self.assertRaisesRegex(ValueError, "same stores"):
            compare_stores(self.alerts.iloc[:-1], 42)

    def test_monthly_scenario_includes_shared_support_once(self):
        case = business_case(self.totals, checks=10)
        self.assertAlmostEqual(case.iloc[0].net_eur, -3.50)
        self.assertAlmostEqual(case.iloc[2].net_eur, 11.50)
        self.assertAlmostEqual(case.iloc[2].labour_per_check, 2 / 3)

    def test_three_product_store_never_gets_five_checks(self):
        table = budget_check(self.frame, (1, 5))
        self.assertEqual(table.checks.tolist(), [2, 6] * 3)
        self.assertEqual(table.early_recall.tolist(), [0., 1., 0., 1., 0.5, 1.])

    def test_noon_list_has_no_afternoon_outcomes(self):
        cfg = read_settings(Path(__file__).resolve().parents[1] / "config.yaml")
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            settings = Settings(cfg.dataset, cfg.experiment, cfg.raw, out)
            save_checks(self.frame, self.alerts, self.totals, settings, "holdout")
            staff = pd.read_csv(out / "holdout_noon_list.csv")
            self.assertEqual(list(staff), ["day", "city_id", "store_id", "rank", "product_id"])
            self.assertEqual(list(staff.product_id), [1, 1])
            with duckdb.connect() as db:
                self.assertEqual(len(db.read_parquet(str(out / "holdout_predictions.parquet"))), 6)

    def test_incomplete_final_week_fails(self):
        start, end = date(2024, 6, 26), date(2024, 7, 2)
        missing = dict(first_day=start, last_day=end, observed_days=6)
        with self.assertRaisesRegex(ValueError, "expected"):
            validate_period(missing, start, end, "Test file")


class ReportVerificationTests(unittest.TestCase):
    def test_all_report_tables_are_required(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "evidence"
            with self.assertRaisesRegex(FileNotFoundError, "Missing evidence folder"):
                report_tables(folder)
            folder.mkdir()
            with self.assertRaisesRegex(FileNotFoundError, "holdout_summary.csv"):
                report_tables(folder)

            for name in REPORT_TABLES:
                (folder / name).write_text("value\n1\n")
            self.assertEqual(len(set(report_tables(folder))), 15)

            summary = folder / "holdout_summary.csv"
            summary.rename(folder / "unrelated.csv")
            with self.assertRaisesRegex(FileNotFoundError, "holdout_summary.csv"):
                report_tables(folder)
            summary.touch()
            with self.assertRaisesRegex(ValueError, "Empty files.*holdout_summary.csv"):
                report_tables(folder)


if __name__ == "__main__":
    unittest.main()
