# Model card for the noon grocery list

**Reviewed 16 December 2026.** I tested the model on past records. A store trial would show whether staff can refill shelves in time.

## Who would use it?

At noon, a store manager could use the list to decide which shelves staff should visit first. For each product on the list, staff would check how much is left and whether there’s more in the stockroom. The records don’t show deliveries or spare stock. I would keep ordering decisions and staff reviews outside this project.

## What I used

I trained a logistic regression on 489,361 eligible product records from 28 March to 25 June 2024 in city 0, category 4. Each row represents one product in one store on one day. I combined past sales and stock records with the weekday, holiday flag and the current morning’s figures. I filled missing inputs with training medians, added missing-value indicators where needed and standardised the inputs. [Data and fields](data-dictionary.md)

## How well did it work?

I compared the methods across 289 stores from 26 June to 2 July. Each method chose its own products for 10,114 checks. The morning model gave 31.61 early warnings per 100 checks. The simple rule gave 24.73 and the model using only past records gave 24.91.

Of the products on the morning model’s lists, 42.41% ran out that afternoon. Of all the products that were in stock at 11:00 and ran out that afternoon, 43.76% appeared on the lists. [Results](../evidence/results.md)

## Where did it struggle?

The list missed 5,512 afternoon stockouts and included 5,825 products that stayed available through the afternoon window. A product can run out between two hourly observations. The file doesn’t show the exact minute, spare stock or what staff could do. One city, one category and one final week give limited evidence about other stores or seasons.

## Who could lose out?

The model missed a larger share of stockouts among slower sellers. For products that first ran out between 13:00 and 17:00, it listed 37.49% of slower sellers and 44.05% of faster sellers. During a trial, I would compare how long shelves stay empty for each group. The records contain no information about individual shoppers.

The code is in commit `fad2185`. The [final run](../evidence/holdout_runs.json) is `301eb326b00242d0bb078452987f2263`. I followed the reporting structure in [Mitchell et al. (2019)](https://arxiv.org/abs/1810.03993).
