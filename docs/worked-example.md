# What the manager would see at noon

I looked at store 0 on 2 July 2024. The last completed stock record was for 11:00. Seventeen products in the selected category were available then. I ranked them and kept the first five.

The [noon list](../evidence/noon_list.csv) shows the products in order. I added the last column here after checking the [afternoon records](../evidence/holdout_example.csv).

| Order | Product | First recorded stockout that afternoon |
| ---: | ---: | --- |
| 1 | 41 | 15:00 |
| 2 | 136 | None |
| 3 | 70 | None |
| 4 | 190 | None |
| 5 | 796 | 17:00 |

Product 796 took the last place on the list. Product 21 came sixth, just 0.015 behind it, and ran out at 15:00. The simple rule put product 21 third. It also listed products 41 and 207, which both ran out. That gave the rule three early warnings and the morning model two.

Across all 289 stores and seven test dates, the morning model gave 696 more early warnings than the simple rule and 678 more than the model using past records alone. The result for store 0 shows why I would still compare the morning model with the simple rule in a trial.

[How to run the project](../README.md) / [All three lists for this store](../evidence/holdout_sample_alerts.csv) / [Full results](../evidence/results.md)
