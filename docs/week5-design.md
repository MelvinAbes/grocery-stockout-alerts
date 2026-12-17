# Week 5 · How the pipeline works

I used the [Week 3 design](week3-solution-design.md) to compare three ways of choosing up to five products per store each day. The noon list gives staff the product codes in the order I would check the shelves. If a shelf is nearly empty, staff can look for spare stock.

## How the data is prepared

The project downloads the training Parquet file and checks its SHA-256 to confirm the version. DuckDB checks for missing dates, duplicate rows, wrong stock flags and hourly lists with missing entries. It then calculates the inputs used by the models.

I used records through 28 May to choose a city and category. I counted each store on each date once. For example, ten stores over ten days give 100 store-days. A city and category needed at least 10 stores, 100 store-days with at least 10 products in stock at 11:00, 100 afternoon stockouts and 50 stockouts first recorded at 13:00 or later.

Of the groups that met those conditions, city 0 and category 4 had the most store-days with at least ten products in stock at 11:00. I still included days with fewer products. If only three were available, the list had three.

| Information | How it’s used |
| --- | --- |
| 11:00 stock record | Products shown as in stock in the last completed hour can appear in the noon list. All three methods use this rule. |
| Morning records | The morning model uses sales and stock from 06:00 to 11:00, including sales from 09:00 to 11:00. |
| Past records | The models use records from the previous 7 and 28 calendar days. When calculating past stockout rates, only days when a product was eligible at noon count. |
| Calendar | The models use the weekday and the publisher’s holiday flag. |
| Afternoon outcome | A stockout is the first out-of-stock flag from 12:00 to 17:00. If it first appears at 13:00 or later, the alert has at least one recorded hour of warning. |

The predictors leave out the current day’s totals, afternoon observations, weather and promotions. The hourly file does not tell us the exact minute a product ran out or what a store worker would have done after receiving the alert.

## What the three methods do

1. **Historical rule.** Use the product’s stockout rate over the last 28 calendar days. Give the overall training rate the weight of five days so products with little history get a more stable score.
2. **Historical logistic regression.** Use past stock and sales records and calendar information. scikit-learn fills missing values and scales the inputs using only the training data for that week.
3. **Morning logistic regression.** Use the same setup and add morning sales, sales in the last three hours, the number of morning hours out of stock, and how morning sales compare with the product’s recent average.

```mermaid
flowchart LR
    A["Training Parquet"] --> B["Check data and choose pilot"]
    B --> C["Build noon inputs"]
    C --> D["Train and score"]
    D --> E["Save alert lists"]
    D --> F["Log results in MLflow"]
```

## How the comparison works

The four validation weeks start on 29 May, 5 June, 12 June and 19 June 2024. I trained the models before each week and updated the sales and stock figures each day. For example, Tuesday’s list can use Monday’s results. The final test covers 26 June to 2 July.

All methods get the same candidates and the same number of checks. The pipeline sorts by score and uses product ID to break ties. The main measure is how many stockouts the manager could have spotted at least one recorded hour early per 100 checks. The target from Week 1 was two more early warnings per 100 checks when morning data is added. The results also show how many alerts were right and how many stockouts made it onto the list.

The tests cover the hourly cutoff, ranking and the validation split. One test replaces afternoon sales and stock records and checks whether the inputs at noon stay the same. The four validation weeks and the separate final week cover one city and category. Stores elsewhere or in another season could see different results.

[Week 5 results](../evidence/results.md#four-validation-weeks) · [Week 7 evaluation](progress-walkthrough.md)
