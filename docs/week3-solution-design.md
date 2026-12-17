# Week 3 · Solution design

The [Week 1 plan](week1-project-initiation.md) asks which shelves staff should check at noon before products run out. I’ll compare a model that uses past data with the same model after adding that morning’s sales and stock records.

## What the model will predict

Each prediction is for one product in one store on one day. At noon, I’ll only rank products that were in stock in the 11:00 record. I’ll check whether each product first shows as out of stock from 12:00 to 17:00. An alert counts as an early warning when that first record is at 13:00 or later.

![Week 3 design showing how sales and stock records lead to a noon list and how afternoon records show whether the warnings were right](week3-data-flow.png)

In the diagram, “train labels” are the answers for earlier days. For each of those days, I know which products ran out that afternoon. For the day I’m predicting, I keep the afternoon records separate until I’ve made the list.

## Where the data comes from

I’ll use the publisher’s public Parquet file and check its SHA-256 so every run uses the same version. The data has coded store and product IDs, dates, sales and out-of-stock flags. I’ll download it from the publisher and keep the raw file outside Git. [FreshRetailNet-50K](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

| Data check | Plan |
| --- | --- |
| Completeness | **Green.** The file has the fields I need. I’ll check for missing rows or values and make sure each hourly record has 24 entries. |
| Consistency | **Green.** I’ll check for duplicate records, confirm the stock flags are 0 or 1, and compare hourly values with daily totals. |
| Timeliness | **Amber.** The replay assumes the completed 11:00 record is available by noon. A live system would need to check when that record arrives. |
| Accuracy | **Amber.** The data shows whether a product was out of stock by hour. Exact times and quantities on hand are unavailable. |

I’ll choose one city and category using dates before the first validation week. Both models will see the day of the week, holidays and records from completed days. The morning model will also see sales and stock from 06:00 to 11:00, including sales in the last three hours and how morning sales compare with a typical morning. Afternoon stock records will be used to check the predictions.

## How I’ll compare the models

| Approach | What it uses |
| --- | --- |
| Simple historical rule | How often the product ran out on eligible days in the last 28 calendar days. Where there is little history, the overall rate from training helps fill the gap. |
| Logistic regression with history | Completed days and calendar information. |
| Logistic regression with history and morning data | The same model with morning sales and stock records added. |

For the first comparison, I’ll train on records through 28 May 2024 and predict the next seven days. I’ll then add that week to the training data and repeat the process for the weeks starting 5, 12 and 19 June. Each method will choose up to five products per store each day from the same set of products.

I’ll count how many listed products ran out, how many stockouts the list missed and how often the warning came early. My target is **two more early warnings per 100 checks** than the model using history alone. I’ll set aside 26 June to 2 July for the final test.

## Tools for the first version

| Part | Tool and reason |
| --- | --- |
| Download and store the data | Python and Parquet. Save a fixed version of the original file. |
| Check the data and build inputs | DuckDB and SQL. Read the Parquet file locally and check the hourly records. |
| Train the models | scikit-learn. Use the same logistic regression setup in both comparisons and fit preprocessing on each training set. |
| Save alerts and track runs | CSV for the lists and MLflow with SQLite for the results. |
| Keep versions of the code | Git stores the code, tests, settings, notes and selected results. The raw data, Python environment and full set of outputs stay on my laptop. |

I’ll put the pipeline in `src/` and add a test in `tests/` for the noon cutoff. Then I’ll run all three approaches and log the results in MLflow.

The [current diagram](pipeline.png) shows how the final version separates the noon list from the afternoon records.
