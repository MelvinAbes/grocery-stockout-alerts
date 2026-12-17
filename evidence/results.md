# What the noon lists showed

Adding the morning’s records gave about seven more early warnings per 100 checks in the final week. It also helped in all four validation weeks. I would test the list in stores to find out how often staff have spare stock and enough time to refill a shelf.

## How I chose the stores

The [training audit](data_audit.json) covered 4.5 million rows over 90 days. I found 50,000 store and product pairs across 898 stores in 18 coded cities. Each pair had 90 dates. The hourly records agreed with the daily totals. There were no duplicate keys or invalid hourly lists.

I used records through 28 May to [choose a city and category](scope_audit.csv). City 0 and category 4 had the most store-days with at least ten eligible products among the groups that met the original conditions. The median was 19 products. All methods used the same 289 stores.

## Four validation weeks

I trained each model on earlier dates. The same fitted model then scored its own training dates and the next seven days. The table shows early warnings per 100 checks. The gap is the morning model’s training score minus its score on the next week.

| 2024 dates | Rule | History only | Morning, training | Morning, next week | Gap |
| --- | ---: | ---: | ---: | ---: | ---: |
| 29 May to 4 June | 16.83 | 16.11 | 31.00 | 24.20 | +6.80 |
| 5 to 11 June | 23.18 | 21.93 | 30.27 | 29.90 | +0.37 |
| 12 to 18 June | 24.65 | 25.32 | 30.20 | 33.38 | −3.17 |
| 19 to 25 June | 19.55 | 20.39 | 30.44 | 26.38 | +4.07 |

In the first week, 5,843 of 40,691 eligible products ran out between 13:00 and 17:00 (14.4%). In week three, the share rose to 7,915 of 37,973 (20.8%). All three methods had more chances to give an early warning that week. The morning model scored higher in training in three weeks and higher in validation in one. The training periods overlap, so I didn’t treat them as independent samples.

Across 40,460 checks per method, the rule gave 8,517 early warnings, history alone gave 8,471 and the morning model gave 11,516. The morning model’s precision was 37.48%. It gave 7.53 more early warnings per 100 checks than history alone and 7.41 more than the rule. I used the original counts before rounding.

[Weekly scores](validation_folds.csv) / [Totals](validation_summary.csv) / [Errors](validation_errors.csv) / [Store comparisons](validation_paired.csv)

## Would another list length help?

I used the same validation scores and changed how many products staff could check. With three products, the morning model gave 30.87 early warnings per 100 checks, but the list covered only 27.62% of stockouts between 13:00 and 17:00. Five products raised that share to 42.45% and seven raised it to 54.89%. Early warnings per 100 checks fell to 28.46 and 26.29 respectively. At two minutes per product, five fit the ten minutes I allowed. [Full comparison](validation_budgets.csv)

## Final test

I fitted the two models once using 489,361 eligible records through 25 June. I then replayed 26 June to 2 July using the same settings. The test covered 35,873 eligible rows. In 2,022 store-days there were five checks, and in one there were only four.

| Method | Checks | Correct alerts | Early warnings | Precision | Early per 100 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Simple rule | 10,114 | 3,205 | 2,501 | 31.69% | 24.73 |
| History only | 10,114 | 3,357 | 2,519 | 33.19% | 24.91 |
| History and morning | 10,114 | 4,289 | 3,197 | 42.41% | 31.61 |

The morning model gave 678 more early warnings than history alone, or 6.70 per 100 checks. That cleared my target of two. It gave 696 more than the rule. In a paired comparison against history alone, it did better in 214 stores, tied in 32 and did worse in 43.

I resampled 289 stores with replacement 2,000 times using seed 42. I kept each store’s whole week together and compared both methods in the same sample. The middle 95% of the differences ranged from 5.80 to 7.63 per 100. This measures variation across these stores. All stores shared the same dates, so it leaves uncertainty about other weeks.

[Final scores](holdout_summary.csv) / [Paired comparisons](holdout_paired.csv) / [One store](holdout_example.csv) / [Run details](holdout_run.json)

## Where the list went wrong

Of the 10,114 products on the morning model’s lists, 5,825 stayed in stock, 1,092 ran out at noon and 3,197 ran out later that afternoon. Another 5,512 products ran out without appearing on a list. In [store 0](../docs/worked-example.md), one of those products came sixth.

I split products in each store into two groups using their average sales over the previous 28 days. Among products that first ran out between 13:00 and 17:00, the list included 1,444 of 3,852 at or below the store’s median (37.49%) and 1,753 of 3,980 above it (44.05%). The gap grew from 3.92 percentage points in validation to 6.56 in the final week. A product might sell slowly because it was often unavailable. I would check its stock records before drawing conclusions about demand. [Final error counts](holdout_errors.csv)

## What it could cost

The following assumptions are for a trial. The dataset doesn’t contain staff wages, margins or the number of sales a refill would save. I assumed two minutes for a check at €20 an hour, about €0.67. I allowed six missed purchases at €1 each for a preventable stockout. Some customers may buy an alternative instead.

I used 150 checks per store over 30 days. That’s five hours of staff time or €100 with either approach. I compared the extra warnings against the simple rule. Charging the same checking time again would count it twice. I allowed €10 a month for computing and storage and two hours of maintenance at €30 per hour. Sharing €70 across 20 stores costs €3.50 each.

| Extra warnings that prevent a €6 loss | Validation net per store | Final week projected to 30 days |
| --- | ---: | ---: |
| None | −€3.50 | −€3.50 |
| 25% | €13.18 | €11.98 |
| 50% | €29.86 | €27.47 |
| 75% | €46.53 | €42.95 |

The morning model gave 696 more early warnings than the simple rule in 10,114 checks. At that rate, 150 checks would give 10.32 extra warnings a month. If half of them prevented a €6 loss, the store would keep €30.97 before shared costs and €27.47 after them. I used the unrounded rate in this calculation.

About 5.65% of the extra warnings would have to prevent a €6 loss to cover €3.50. If only the morning list needed five extra hours of paid work, the additional €100 would wipe out the estimated gain. I assumed staff had the same chance of acting on a warning with either method. Setup costs, extra refill time and waste could lower the return.

[Validation assumptions](validation_value.csv) / [Final-week projection](holdout_value.csv) / [Trial and stop rules](../docs/reproducibility.md#what-happens-during-a-trial)

## Can I repeat the result?

All 15 tests of the data and models passed. I then used [a separate script](../scripts/verify_results.py) to compare the 151,722 alerts from all three methods with the hourly records. They all matched. I added a sixteenth test to check that the script stops if a saved table is missing or empty.

Processing the final week took [3.50 seconds](holdout_run.json) on my laptop. I timed the data checks, model training, ranking, evaluation and saving the results. I excluded the download and MLflow logging.

[Original validation runs](validation_runs.json) / [Final runs](holdout_runs.json) / [How to reproduce the results](../docs/reproducibility.md)
