# Changes to the project

I made each list at noon and allowed up to five products per store. The scores below are early warnings per 100 checks.

| Date | What I changed | Why | What happened to the result |
| --- | --- | --- | --- |
| 16 December 2026 | I made the verification script check all 15 saved CSV files by name. | With the evidence folder missing, the script reported a match without comparing any tables. | All 15 tables matched. The final score stayed at 31.61. |
| 16 December 2026 | Compared training and validation scores, stores, sales groups and costs in `fad2185`. I also saved the final MLflow runs and separated the noon list from the afternoon results. | I wanted to see which stores benefited and which products the list missed. | The morning model still scored 28.46 in validation and 31.61 in the final week. It beat the history model in 214 of 289 stores. |
| 16 December 2026 | Saved the earlier final-week code and results in Git as `5938b2b`. I had run the replay locally on 29 November. | The earlier Git version covered only development. I needed to keep the separate test and diagram with the project. | The final score was 31.61 against 24.91 for history alone. Saving the files didn’t change either score. |
| 14 November 2026 | Built the first comparison, added MLflow logging and kept the four weekly results in `9822b89`, `6796985` and `81e6a97`. | I wanted to see what the morning records added with the same number of checks. | Validation rose from 20.94 with history alone to 28.46 with morning data. The difference was 7.53 before rounding the two scores. |
