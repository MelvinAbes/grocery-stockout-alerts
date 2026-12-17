# How to reproduce the results

I ran the project on 16 December 2026 with Python 3.13.5 on an Apple silicon Mac running macOS 27.3. DuckDB used four threads and a 4 GB memory limit. I limited BLAS to two threads when fitting the models.

## Run the checks

Follow the [setup instructions](../README.md#run-the-project) first. With the environment active, run these commands from the folder containing `config.yaml`.

```bash
python -m pip check
python -m unittest discover -s tests -v
python -m src
python scripts/verify_results.py
```

I trained the models again before each of the four validation weeks. For the final test, I trained them once on data through 25 June 2024. Each day from 26 June to 2 July, the morning model also used that day’s records up to 11:00.

| Morning model | Products listed | Early warnings | Early warnings per 100 checks |
| --- | ---: | ---: | ---: |
| [Four validation weeks](../evidence/validation_summary.csv) | 40,460 | 11,516 | 28.46 |
| [Final week](../evidence/holdout_summary.csv) | 10,114 | 3,197 | 31.61 |

For a quick check, look at [store 0 on 2 July](worked-example.md). Product 41 should come first and product 796 fifth.

The verification script needs all 15 original CSV files in `evidence/`. If one is missing or empty, restore it from the repository. The script checks the lists against the hourly stock records and compares the tables in `outputs/` with the saved results. This comparison assumes the original dates, models and limit of five products per store.

## Find the exact run

The code used for the report matches commit `fad2185a817c7340b1e01952fd1f4ef542fc3209`. I used dataset version `01a4be637d72261d180f14a96c3c1aec8c0c1e1e`.

I updated the Git author details after the experiments. MLflow kept the original commit IDs. I checked that the Python files, settings and dependencies matched for each pair.

| Experiment | Commit saved by MLflow | Matching commit in this repository |
| --- | --- | --- |
| [Week 5 validation](../evidence/mlflow-runs.json) | `60ea8a9` | `6796985` |
| Four validation weeks and final test | `581789a` | `fad2185` |

MLflow saves new runs in `outputs/mlflow.db` and gives each run a new ID. These are the original IDs for the morning model.

| Stage | MLflow run ID |
| --- | --- |
| [Validation](../evidence/validation_runs.json) | `32260944ae6049aab454f91a11efb66d` |
| [Final week](../evidence/holdout_runs.json) | `301eb326b00242d0bb078452987f2263` |

The [validation summary](../evidence/run_summary.json) says `holdout_scored: false` because validation stops before the final week. The [final test](../evidence/holdout_run.json) has its own record.

## What to check if something goes wrong

| Problem | Who would check it | First step |
| --- | --- | --- |
| A download fails or its checksum differs | Data engineer | Check the version in `config.yaml` and download that version again. |
| The 11:00 record is late or incomplete | Data engineer | Tell the manager to use the usual routine while checking the missing records. |
| A row appears twice or an hourly value is missing | Data engineer | Check the store, product and date in the source file. Run `python -m src.pipeline --audit-only` on the corrected training data. |
| The model gives fewer early warnings | Analyst | Check stock codes, recording times and product changes. Compare both methods on the same dates. |
| There’s no spare stock | Store manager | Record why staff couldn’t refill the shelf and follow the store’s usual ordering process. |

## When to train again

A successful refill can make a good prediction look wrong. I would track the weekly score in stores where staff didn’t use the model’s list. In validation, the model gave 28.46 early warnings per 100 checks. If the score fell below 23 for two weeks in a row, I would check the data first. If the records were complete, I would retrain the model.

To test new data, start a separate branch and keep the original results for comparison. Update the version, checksums, row count and dates in `config.yaml`, including the four validation weeks. Reserve a new week for testing. I already used 26 June to 2 July for this report.

For local files, replace the paths below with the locations of the two Parquet files. Both commands accept `--skip-tracking` to skip MLflow.

```bash
python -m src.pipeline --train data/raw/train.parquet
python -m src.holdout --train data/raw/train.parquet --eval data/raw/eval.parquet
```

I would keep the existing version if the new model gave fewer than two extra early warnings per 100 checks over the model using past records alone, or if shelves stayed empty longer in the trial.

## What happens during a trial

I would pair 20 stores with similar sales and past stockout hours. For each pair, I would randomly pick one store to use the morning model. The other would use the simple rule. Staff would check up to five products a day for four weeks.

The main question is how long shelves stay empty. I would compare hours out of stock from 12:00 to 17:00 per 100 eligible products, then check slower and faster sellers separately. Staff would record time spent, successful refills and waste.

- **Pause** if stores using the model have more stockout hours than the other stores for two weeks in a row.
- **Expand** only if the model cuts stockout hours by at least 5% compared with the rule, checks take at most ten minutes a day and slower sellers spend no extra time out of stock.
