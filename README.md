# Which groceries could run out this afternoon?

I assumed staff could spend ten minutes at noon checking the shelves for products that might run out that afternoon. At two minutes per product, that leaves time for five. I used past sales and stock records to see which five the store should look at first.

In the final week, the model that used the morning’s records gave **31.61 early warnings per 100 checks**. A simple rule based on past stockouts gave **24.73**. I counted a warning as early if the product first appeared out of stock that afternoon between 13:00 and 17:00.

These are predictions for past dates. The records show when products ran out. They can’t tell me whether staff had spare stock to refill the shelves.

View the [project on GitHub](https://github.com/MelvinAbes/grocery-stockout-alerts).

[Watch the video demonstration](https://youtu.be/xCJUV7Pr1uI).

[Five products for one store](evidence/noon_list.csv) / [What happened later](evidence/holdout_example.csv) / [Results and costs](evidence/results.md)

![Early warnings per 100 checks in the final week](docs/final-comparison.png)

## Run the project

I tested the project on a Mac with Apple silicon and Python 3.13.5. Open a terminal in the folder containing `config.yaml`. For a first run on macOS or Linux, use the commands below.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m src
python scripts/verify_results.py
```

On Windows, replace the first two commands with `py -3.13 -m venv .venv` and `.venv\Scripts\Activate.ps1` in PowerShell. On a Mac with the environment already set up, run `.venv/bin/python -m src` in the PyCharm terminal.

The first run downloads two Parquet files (about 115 MB together) and checks their SHA-256 fingerprints. If you already have the [training file](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K/resolve/01a4be637d72261d180f14a96c3c1aec8c0c1e1e/data/train.parquet) and [test file](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K/resolve/01a4be637d72261d180f14a96c3c1aec8c0c1e1e/data/eval.parquet), put them in `data/raw/` as `train.parquet` and `eval.parquet`.

You can run all 16 tests without the dataset. The report covers the 15 tests of the data and models. One more test checks what happens if a saved table is missing or empty.

After the full run, `python scripts/verify_results.py` looks for all 15 CSV files in `evidence/`. It checks each alert against the original hourly records and compares the new results with the saved tables.

## What to look for

The main command runs `python -m src.pipeline` for four validation weeks, then `python -m src.holdout` for the separate test week. Each run writes fresh files to `outputs/`. The copies in `evidence/` stay unchanged.

| Method | Validation | Final week |
| --- | ---: | ---: |
| Simple rule based on the last 28 days | 21.05 | 24.73 |
| Model using past records | 20.94 | 24.91 |
| Same model with the morning’s records | 28.46 | 31.61 |

Both columns show early warnings per 100 checks. Each method considered the same products that were in stock at 11:00. If a product on the list ran out at noon, I counted the prediction as correct, but staff had no recorded time to act.

| File in `outputs/` | What I use it for |
| --- | --- |
| `holdout_noon_list.csv` | See the order in which staff would check products. Filter by day and store. |
| `holdout_example.csv` | See every eligible product in store 0 on 2 July, including those left off the list. |
| `validation_folds.csv` and `validation_budgets.csv` | Compare training with later weeks and see what happens with three, five or seven checks. |
| `validation_summary.csv` and `holdout_summary.csv` | Compare the three methods on the same stores and dates. |
| Files ending in `_errors.csv`, `_paired.csv` or `_value.csv` | Inspect missed stockouts, variation across stores and cost assumptions. |
| Files ending in `_predictions.parquet` | Review inputs, all three scores and the actual outcomes after the day ends. |

## Check the experiments

Run `mlflow ui --backend-store-uri sqlite:///outputs/mlflow.db` and open the local address it prints. Choose **M516 Grocery Stockout Alerts**. A full run creates three validation runs and three final runs. The final morning model in the report is `301eb326b00242d0bb078452987f2263`. A new run gets a new ID.

The [validation records](evidence/validation_runs.json) and [final records](evidence/holdout_runs.json) include the code revision, data version, settings and scores. The earlier [Week 5 log](evidence/mlflow-runs.json) covers validation only. The [guide to reproducing the results](docs/reproducibility.md#find-the-exact-run) shows which Git commit matches each saved run.

To redraw the two report figures, run `python scripts/figures.py` with Matplotlib 3.11.2. The [Week 3 diagram](docs/week3-data-flow.png) shows the original design. The [Week 7 chart](docs/week7-evaluation-chart.png) shows the same final-week scores as the chart above.

## Project notes

- [Data dictionary and source](docs/data-dictionary.md), [model card](docs/model-card.md) and [change log](CHANGELOG.md)
- [Week 1 question](docs/week1-project-initiation.md), [Week 3 design](docs/week3-solution-design.md) and [Week 5 implementation](docs/week5-design.md)
- [Week 7 evaluation](docs/progress-walkthrough.md), [worked example](docs/worked-example.md) and [current flow diagram](docs/pipeline.png)

## Data and related work

I used [FreshRetailNet-50K](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K) from Dingdong-Inc under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). I calculated past averages, selected one city and category and built new alert lists from the coded records. [Wang et al. (2025)](https://arxiv.org/abs/2505.16319) explain why sales alone can hide demand when a product is unavailable. [JacobWillson13](https://github.com/JacobWillson13/freshretail-stockout-prediction) ranks products for the next day. My question concerns the same afternoon, with a separate five-product limit for each store.
