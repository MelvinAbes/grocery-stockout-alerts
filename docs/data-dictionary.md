# What the grocery records mean

I used Dingdong-Inc’s [FreshRetailNet-50K](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [fixed version](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K/commit/01a4be637d72261d180f14a96c3c1aec8c0c1e1e) and both file fingerprints are in [config.yaml](../config.yaml).

Each source row covers one product at one store on one date. The first file has 4,500,000 rows from 28 March to 25 June 2024. The second has 350,000 rows from 26 June to 2 July. I used only the earlier file to choose the city and category and to fit the models.

## Original fields used in the project

| Field | Type and allowed values | What I used it for |
| --- | --- | --- |
| `city_id` | Integer code | Groups stores by city. City 0 was selected. |
| `store_id` | Integer code | Keeps each store’s list separate. |
| `first_category_id` | Integer code | I used category 4. The file gives a code for each category but no product names. |
| `product_id` | Integer code | Identifies a product and breaks ties in the ranking. |
| `dt` | Date string, YYYY-MM-DD | Sorts days. I call it `day` after conversion. |
| `hours_sale` | List of 24 finite, non-negative numbers | Scaled hourly sales, starting at midnight. They can’t be read as euros or literal units sold. |
| `hours_stock_status` | List of 24 flags, 0 in stock or 1 out of stock | Shows when the product was unavailable. Index 11 in Python is the 11:00 slot. |
| `holiday_flag` | Integer, 0 or 1 | Indicates a holiday. I assume it’s known before noon. |
| `sale_amount` | Scaled daily sales, non-negative | Checks whether the 24 hourly sales add up. I exclude today’s total from the noon inputs. |
| `stock_hour6_22_cnt` | Integer, 0 to 16 hours | Cross-checks out-of-stock flags for 06:00 through 21:00. |

## Inputs and outcomes I calculated

| Field | Type and range | Meaning |
| --- | --- | --- |
| `eligible` | Boolean | True if the product was in stock at 11:00. Only these rows reach the ranking. |
| `weekday_sin`, `weekday_cos` | Numbers from −1 to 1 | Two values represent the weekly cycle so Sunday and Monday stay close together. |
| `past_7_sales`, `past_28_sales` | Non-negative scaled averages, possibly missing | Mean daily sales over the preceding 7 or 28 calendar days. |
| `past_7_stockout_hours`, `past_28_stockout_hours` | Mean hours per day, 0 to 16, possibly missing | Average time unavailable during the daytime window. |
| `past_7_event_rate`, `past_28_event_rate` | Number from 0 to 1, possibly missing | Share of earlier eligible days with an afternoon stockout. |
| `past_28_eligible_days`, `past_28_events` | Integers, 0 to 28 | Number of eligible days and how often a stockout followed. The rule uses both. |
| `morning_sales`, `recent_3h_sales` | Non-negative scaled totals | Sales from 06:00 to 11:00 and from 09:00 to 11:00, including the last slot. |
| `morning_out_hours` | 0 to 6 before filtering, 0 to 5 for ranked products | Counts the hours out of stock from 06:00 through 11:00. A product can only make the list if it was in stock at 11:00. |
| `morning_sales_vs_28d` | Signed number, possibly missing | Compares this morning with the previous 28 mornings. Positive means sales were above average. I used `ln(1 + morning sales) − ln(1 + average morning sales)`. |
| `event` | 0 or 1 for eligible products | Did the product first show as unavailable that afternoon between 12:00 and 17:00? |
| `outcome_hour` | Integer from 12 to 17, else blank | First out-of-stock slot in that window. The sample calls this `first_recorded_oos_hour`. |
| `actionable` | Boolean | True if the first afternoon flag was at 13:00 or later. This leaves at least one recorded hourly interval. |
| `risk_score` | Number from 0 to 1 | Ranking score for any afternoon stockout. I don’t use it as an exact probability. |
| `rank` | Integer from 1 to 5 on the list | Which product staff would look at first. In the full predictions file the method-specific rank is blank for unselected items. |
| `sales_group` | lower, higher or unknown | I compared past 28-day sales with the median among eligible products in that store that day. Ties go in the lower group. Missing histories stay separate. |

## How the files connect

The [download code](../src/ingest.py) checks both files against their SHA-256 checksums. The [data preparation code](../src/features.py) calculates past averages and keeps the afternoon outcomes separate. The [models](../src/models.py) then score and rank the products in each store.

I retrained the models before each of the [four validation weeks](../src/pipeline.py) and trained them once more for the [final week](../src/holdout.py). The [evaluation code](../src/evaluation.py) saves the noon list separately from the results. The [tracking code](../src/tracking.py) records each run in MLflow.

**What I assumed.** I treated the 11:00 record as available by noon. The data can’t confirm when stores would send it. I counted only the first afternoon stockout for each product in each store that day. At the start of the dataset, the averages use however many earlier days are available. Low sales can also mean the product was unavailable, so sales alone can understate demand.
