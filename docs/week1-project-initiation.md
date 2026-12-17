# Week 1 · Project plan

When a product runs out, the store can lose a sale. I want to see whether that morning’s sales and stock records help staff decide which shelves to check at noon. I’m allowing ten minutes for this. At two minutes per product, which five are most likely to run out that afternoon?

## What could go wrong

Today’s sales total includes purchases made after noon. Using it would make the model look better than it could be in a real store. I plan to change the afternoon records in a test and check that the figures used at noon stay the same.

## What I’ll predict

At noon, I’ll rank products that were in stock in the last completed hour by their risk of running out before 18:00.

- **Early warnings per 100 checks** measures how often staff get at least one recorded hour to act. My target is two extra early warnings per 100 checks compared with the model using past records alone.
- **Precision** tells me what share of the listed products run out that afternoon, including those that run out at noon.

| Feasibility check | What I know so far |
| --- | --- |
| Data availability | **Green.** FreshRetailNet-50K has hourly sales and stock records. |
| Legal and ethical use | **Green.** The publisher provides coded data under CC BY 4.0. I’ll credit the source and keep the original codes. |
| Technical effort | **Green.** I’ll start with one city and one category so the project can run locally. |
| Business value | **Amber.** The alerts could help staff decide what to check. A trial in stores would show whether those checks prevent stockouts. |

## Who would use it

| Person | What they need |
| --- | --- |
| Store manager | A short list of products to check while there is time to act. |
| Replenishment planner | A clear view of how often the list worked and whether it changed from week to week. |
| Data engineer | A documented way to rerun the project with the same data. |

| Priority | Feature |
| --- | --- |
| Must have | A noon alert list and a comparison with a simple method using the same five checks. |
| Should have | Saved model runs and an example of one store’s list. |
| Could have | A screen that replays a store’s afternoon. |
| Outside this project | Automatic stock orders. |

## First version and next steps

The first working version will cover one city and one product category. It will list up to five products for each store and show how often those alerts were right on later dates.

My plan is to choose the inputs in Week 3, build the first version in Week 5 and compare the results in Week 7. In Week 9 I’ll document the project and prepare the demonstration.

| Risk | Likelihood | What I’ll do |
| --- | --- | --- |
| The model sees data from after noon | Medium | Set a clear cutoff and add a test for it. |
| There are too few stockouts to compare | Medium | Use the early training dates to find a city and category with enough products and stockouts. |
| The exact minute of a stockout is unknown | High | Report warning time in hours because the data is recorded hourly. |

[Dataset](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K) · [Week 3 design](week3-solution-design.md)
