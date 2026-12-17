# Week 7 evaluation

I compared three ways of choosing up to five products per store at noon. The question was whether that morning’s sales and stock records helped predict which products would run out later that day.

## What I measured

Every product had to be in stock at 11:00. I counted how many products on each list first ran out between 13:00 and 17:00. These were the early warnings. For precision, I counted all correct predictions, including products that ran out at noon.

The dataset doesn’t show which shelves staff normally check. For a simple comparison, I ranked products by how often they had run out in the previous 28 days. I also compared the same model with and without that morning’s records.

The morning model gave 28.46 early warnings per 100 checks across the four validation weeks. The rule gave 21.05 and the model using history gave 20.94. The morning model’s training score was between 30.20 and 31.00. Its weekly validation score varied more, from 24.20 to 33.38.

## Would staff have time to act?

On [25 June in store 0](../evidence/sample_alerts.csv), the morning model listed products 41 and 136. Product 41 ran out at 17:00. Product 136 was already out of stock at noon. Both predictions were correct, but only the first gave staff time to act.

I assumed staff spent the same time checking either list. If half the extra warnings over the simple rule prevented a €6 loss, the [validation estimate](../evidence/validation_value.csv) came to €29.86 per store per month after running costs. A store trial would show how often staff could actually refill the shelves.

## What changed after validation?

For [26 June to 2 July](../evidence/results.md#final-test), adding the morning records gave 6.70 more early warnings per 100 checks than using past records alone. The monthly estimate against the simple rule fell to [€27.47](../evidence/holdout_value.csv).

The model listed 37.49% of the slower-selling products that ran out between 13:00 and 17:00, compared with 44.05% for faster sellers. I would compare both groups again during the [store trial](reproducibility.md#what-happens-during-a-trial).

[Weekly validation scores](../evidence/validation_folds.csv) / [Final-week chart](week7-evaluation-chart.png) / [Full results](../evidence/results.md)
