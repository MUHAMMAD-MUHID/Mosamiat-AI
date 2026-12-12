# Review evidence

These small files let reviewers inspect a forecast and compare models directly in GitHub. They contain saved outputs from dated runs.

## Saved forecast issue

[Forecast values (CSV)](islamabad-20261123T15Z-forecast.csv) · [Weather bulletin](islamabad-20261123T15Z-bulletin.md) · [Verification and recovery notes](../forecast_agent.md)

| Item | Saved value |
| --- | --- |
| Forecast ID | `islamabad_20261123T15Z` |
| Forecast reference | November 23, 2026, 15:00 UTC |
| Actual issue time | November 23, 2026, 15:46 UTC (20:46 PKT) |
| Target window | November 23, 16:00 UTC through November 24, 15:00 UTC, inclusive |
| Coverage | 24 distinct leads × 8 distinct fields = 192 rows |

The CSV is a projection of the saved forecast export. Each row keeps the issue ID, issue and target times, lead, field, value, unit, model name, and model version. The accompanying bulletin uses Pakistan time. Rain probability is a fraction in the CSV and a percentage in the dashboard. Use this issue to inspect the output contract and the link between forecast values and bulletin claims. Model accuracy requires matching those forecasts against verification labels over an evaluation period.

## Model evaluation

| Artifact | Contents |
| --- | --- |
| [September–October 2025 scores](model-scores-2025-sep-oct.csv) | Original research comparison, with 269 scored cases per supported field at lead 24 in each split. |
| [December 2, 2026 evaluation scores](model-scores-2026-dec-02.csv) | Saved 18-month candidate evaluation (version `2020261202`), with 312 scored cases per supported field at lead 24 in each split. |

Each file has **1,248 data rows**. Filter by `model`, `split`, `metric` and `horizon_hours`. `pairs` counts in-window issue/target pairs. `labels` counts rows with a reference value. `scored` counts cases eligible for comparison. Continuous fields use RMSE, MAE and R². Direction uses circular MAE. Rain probability uses Brier score. Blank score cells mean the measure is inapplicable or undefined. SARIMAX appears only for temperature and humidity.

The files are byte-for-byte copies of the saved comparison tables. Their SHA-256 digests match the original evaluation manifests.

| File | SHA-256 |
| --- | --- |
| `model-scores-2025-sep-oct.csv` | `24ac924258886120045ae3a121c1512b2cb98e820e7e5a925e665801ea736885` |
| `model-scores-2026-dec-02.csv` | `8cea7fe2f55147ccd9bcfca64758c6ea5e52bb29902ff680b6517f6e04abb842` |

See the [model evaluation](../model_evaluation.md) for split dates, results and cautions, and the [evaluator guide](../evaluator_guide.md#reproduce-and-verify) for reproduction commands.
