"""Build noon features and event labels at store, product and day granularity."""

import duckdb
import pandas as pd

from src.settings import Experiment

KEYS = ["city_id", "store_id", "product_id", "day"]
HISTORICAL = [
    "weekday_sin", "weekday_cos", "holiday_flag", "past_7_sales", "past_28_sales",
    "past_7_stockout_hours", "past_28_stockout_hours", "past_7_event_rate",
    "past_28_event_rate", "past_28_eligible_days",
]
MORNING = ["morning_sales", "recent_3h_sales", "morning_out_hours", "morning_sales_vs_28d"]
REQUIRED = {
    "city_id", "store_id", "first_category_id", "product_id", "dt",
    "hours_sale", "hours_stock_status", "holiday_flag", "stock_hour6_22_cnt", "sale_amount",
}


def load_training(connection: duckdb.DuckDBPyConnection, path) -> None:
    connection.read_parquet(str(path)).create_view("raw")
    present = {row[0] for row in connection.execute("DESCRIBE raw").fetchall()}
    if missing := REQUIRED - present:
        raise ValueError(f"Missing columns: {', '.join(sorted(missing))}.")


def audit_source(connection: duckdb.DuckDBPyConnection) -> dict:
    summary = connection.execute("""
        SELECT count(*) AS input_rows,
               min(try_cast(dt AS DATE)) AS first_day,
               max(try_cast(dt AS DATE)) AS last_day,
               count(DISTINCT try_cast(dt AS DATE)) AS observed_days,
               count(DISTINCT city_id) AS cities,
               count(DISTINCT (city_id, store_id)) AS stores,
               count(DISTINCT (city_id, store_id, product_id)) AS store_product_pairs,
               count(*) - count(DISTINCT (city_id, store_id, product_id, try_cast(dt AS DATE)))
                   AS duplicate_keys,
               count(*) FILTER (
                   WHERE city_id IS NULL OR store_id IS NULL OR product_id IS NULL
                       OR first_category_id IS NULL OR try_cast(dt AS DATE) IS NULL
               ) AS missing_key_or_category,
               count(*) FILTER (
                   WHERE hours_stock_status IS NULL OR length(hours_stock_status) <> 24
                       OR list_count(hours_stock_status) <> 24
                       OR list_min(hours_stock_status) < 0 OR list_max(hours_stock_status) > 1
                       OR list_count(list_filter(hours_stock_status, lambda x: x NOT IN (0, 1))) > 0
               ) AS invalid_stock_vectors,
               count(*) FILTER (
                   WHERE hours_sale IS NULL OR length(hours_sale) <> 24
                       OR list_count(hours_sale) <> 24
                       OR list_count(list_filter(hours_sale, lambda x: x < 0 OR not isfinite(x))) > 0
               ) AS invalid_sales_vectors,
               count(*) FILTER (WHERE holiday_flag IS NULL OR holiday_flag NOT IN (0, 1))
                   AS invalid_holiday_flags,
               count(*) FILTER (
                   WHERE sale_amount IS NULL OR NOT isfinite(sale_amount)
                       OR abs(list_sum(hours_sale) - sale_amount) > 0.000001
               ) AS daily_sales_disagreements,
               count(*) FILTER (
                   WHERE stock_hour6_22_cnt IS NULL
                       OR list_sum(list_slice(hours_stock_status, 7, 22)) <> stock_hour6_22_cnt
               ) AS daytime_stock_count_disagreements
        FROM raw
    """)
    names = [column[0] for column in summary.description]
    result = dict(zip(names, summary.fetchone(), strict=True))
    invalid = [
        name for name in ("duplicate_keys", "missing_key_or_category", "invalid_stock_vectors",
                          "invalid_sales_vectors", "invalid_holiday_flags") if result[name]
    ]
    if invalid:
        raise ValueError(f"Training input failed required schema checks: {result}.")
    result["missing_pairs_by_day"] = (
        result["store_product_pairs"] * result["observed_days"] - result["input_rows"]
    )
    return result


def create_daily(connection: duckdb.DuckDBPyConnection, cfg: Experiment) -> None:
    # The source uses hour 0 first. DuckDB lists have one-based indices.
    cutoff, end = cfg.score_hour, cfg.horizon_end_hour
    first = cfg.operating_start_hour + 1
    connection.execute(f"""
        CREATE OR REPLACE VIEW daily AS
        WITH observed AS (
            SELECT city_id, store_id, product_id, first_category_id, cast(dt AS DATE) AS day,
                   holiday_flag, hours_stock_status[{cutoff}] = 0 AS eligible,
                   list_position(list_slice(hours_stock_status, {cutoff+1}, {end}), 1)
                       + {cutoff-1} AS first_flag_hour,
                   list_sum(hours_stock_status[{first}:22]) AS daytime_stockout_hours,
                   list_sum(hours_sale) AS daily_sales,
                   list_sum(hours_sale[{first}:{cutoff}]) AS morning_sales,
                   list_sum(hours_sale[{cutoff-2}:{cutoff}]) AS recent_3h_sales,
                   list_sum(hours_stock_status[{first}:{cutoff}]) AS morning_out_hours
            FROM raw
        )
        SELECT *,
               CASE WHEN eligible THEN (first_flag_hour IS NOT NULL)::INTEGER END AS event,
               CASE WHEN eligible THEN first_flag_hour END AS outcome_hour,
               CASE WHEN eligible THEN coalesce(first_flag_hour >=
                                               {cutoff + cfg.actionable_lead_hours}, false)
                    ELSE false END AS actionable
        FROM observed
    """)


def scope_audit(connection: duckdb.DuckDBPyConnection, cfg: Experiment) -> pd.DataFrame:
    return connection.execute("""
        WITH store_days AS (
            SELECT city_id, first_category_id, store_id, day, count(*) AS rows_in_scope,
                   count(*) FILTER (WHERE eligible) AS candidates,
                   coalesce(sum(event), 0) AS events,
                   count(*) FILTER (WHERE actionable) AS actionable_events
            FROM daily
            WHERE day < ?
            GROUP BY city_id, first_category_id, store_id, day
        )
        SELECT city_id, first_category_id, count(DISTINCT store_id) AS stores,
               count(*) AS store_days, sum(rows_in_scope)::BIGINT AS rows_in_scope,
               sum(candidates)::BIGINT AS eligible,
               median(candidates) AS median_candidates,
               count(*) FILTER (WHERE candidates >= ?) AS qualified_store_days,
               sum(events)::BIGINT AS events,
               sum(actionable_events)::BIGINT AS actionable_events
        FROM store_days
        GROUP BY city_id, first_category_id
        ORDER BY qualified_store_days DESC, stores DESC, city_id, first_category_id
    """, [cfg.fold_starts[0], cfg.minimum_scope_eligible_per_store_day]).fetchdf()


def select_scope(audit: pd.DataFrame, cfg: Experiment) -> tuple[int, int]:
    suitable = audit[
        (audit.stores >= cfg.minimum_scope_stores)
        & (audit.qualified_store_days >= cfg.minimum_scope_qualified_store_days)
        & (audit.events >= cfg.minimum_scope_events)
        & (audit.actionable_events >= cfg.minimum_scope_actionable_events)
    ]
    if suitable.empty:
        raise ValueError("No city and first-level category meets the configured feasibility thresholds.")
    first = suitable.iloc[0]
    return int(first.city_id), int(first.first_category_id)


def build_features(connection: duckdb.DuckDBPyConnection, city: int, category: int) -> pd.DataFrame:
    return connection.execute("""
        WITH history AS (
            SELECT *,
                   sin(2 * pi() * dayofweek(day) / 7) AS weekday_sin,
                   cos(2 * pi() * dayofweek(day) / 7) AS weekday_cos,
                   avg(daily_sales) OVER past_7 AS past_7_sales,
                   avg(daily_sales) OVER past_28 AS past_28_sales,
                   avg(daytime_stockout_hours) OVER past_7 AS past_7_stockout_hours,
                   avg(daytime_stockout_hours) OVER past_28 AS past_28_stockout_hours,
                   avg(event) OVER past_7 AS past_7_event_rate,
                   avg(event) OVER past_28 AS past_28_event_rate,
                   count(event) OVER past_28 AS past_28_eligible_days,
                   coalesce(sum(event) OVER past_28, 0) AS past_28_events,
                   avg(morning_sales) OVER past_28 AS past_28_morning_sales
            FROM daily
            WHERE city_id = ? AND first_category_id = ?
            WINDOW past_7 AS (
                PARTITION BY city_id,store_id,product_id ORDER BY day
                RANGE BETWEEN INTERVAL 7 DAYS PRECEDING AND INTERVAL 1 DAY PRECEDING
            ), past_28 AS (
                PARTITION BY city_id,store_id,product_id ORDER BY day
                RANGE BETWEEN INTERVAL 28 DAYS PRECEDING AND INTERVAL 1 DAY PRECEDING
            )
        )
        SELECT city_id, store_id, product_id, day, weekday_sin, weekday_cos, holiday_flag,
               past_7_sales, past_28_sales, past_7_stockout_hours, past_28_stockout_hours,
               past_7_event_rate, past_28_event_rate, past_28_eligible_days, past_28_events,
               morning_sales, recent_3h_sales, morning_out_hours,
               ln(1 + morning_sales) - ln(1 + past_28_morning_sales) AS morning_sales_vs_28d,
               event, outcome_hour, actionable
        FROM history
        WHERE eligible
        ORDER BY day, store_id, product_id
    """, [city, category]).fetchdf()
