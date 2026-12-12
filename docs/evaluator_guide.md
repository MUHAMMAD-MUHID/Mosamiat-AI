# Evaluator guide

This guide maps the SHINE AgentWeather assignment to evidence in this repository. Start with the [saved forecast issue](evidence/) for a credential-free review, then compare it with the [live dashboard](https://mosamiat-ai.streamlit.app/) and read the [final project report (PDF)](Mosamiat_AI_Final_Project_Report.pdf).

## Inspect one complete forecast issue

1. In **Overview**, record the forecast ID, issue time, and freshness. If the dashboard shows a cached or expired issue, use the timestamp it displays to interpret the forecast.
2. In **Hourly explorer**, select **24 hours**. Verify the fields and units, compare two hours, and export the CSV. The [saved issue](evidence/islamabad-20261123T15Z-forecast.csv) is a separate historical example whose long-format CSV has 192 rows.
3. Open **Alerts** and inspect the evidence behind a reported episode if one exists. In **Bulletin**, check the report's own timestamp. A bulletin can be older than the forecast if its update was skipped or publication is pending.
4. In [GitHub Actions](https://github.com/MUHAMMAD-MUHID/Mosamiat-AI/actions/workflows/pipelines.yml), look for an hourly run with the same issue ID if available. Open the workflow log and look for `verified 192 forecast rows`. A backup run may instead say that the forecast was already verified. Use the [operations guide](forecast_agent.md) to distinguish successful forecast readback from downstream bulletin or drift outcomes.

## Assignment checklist

| Assignment item | Status and evidence |
| --- | --- |
| Forecast all six metric groups over the next 24 hours | **Implemented.** Islamabad, eight fields, leads 1–24. Verify the [forecast schema and dated sample](evidence/) or the live [dashboard](dashboard.md). |
| Hourly ingestion, time alignment, missing-data strategy and derived features | **Implemented.** Open-Meteo supplies weather and CAMS air quality. Source rows are aligned by UTC hour, nulls are preserved in the archive, and model preprocessing handles missing inputs. Inspect [collection](data_collection.md), [features](features.md), [RF preprocessing](../src/mosamiat/modeling/forest.py) and [LSTM preprocessing](../src/mosamiat/modeling/lstm_data.py). OpenWeather and AQICN are examples in the brief. |
| Historical backfill and EDA | **Implemented.** The [data dictionary](data_dictionary.md), [EDA findings](eda_findings.md), and [three notebooks](../notebooks/) explain provenance, coverage and anomalies. Historical labels are provider references. |
| Feature Store, Model Registry and forecasts | **Implemented.** The scheduler preserves raw snapshots in Hopsworks Resources, verifies feature and forecast rows in the Feature Store, and checks the registered model by reloading it. See [storage](storage.md), [training](../src/mosamiat/modeling/training.py) and [registry](../src/mosamiat/modeling/registry.py). |
| Three model families, time-based validation, and a naive baseline | **Implemented with a baseline convention.** SARIMAX, Random Forest and LSTM share chronological comparison cases for the fields they support. At t+24 the preceding day's same-hour value falls at the issue boundary, so the baseline uses target−48h. See the [evaluation protocol](model_evaluation.md) and [baseline code](../src/mosamiat/modeling/baseline.py). |
| Report RMSE, MAE and R² for each metric | **Partial.** The six continuous fields report all three measures. Wind direction uses circular MAE and rain probability uses Brier score. The [score files](evidence/#model-evaluation) include eligible case counts and undefined values. |
| Daily and drift-triggered training, validation-gated replacement | **Implemented.** The [scheduler](../src/mosamiat/scheduled.py) and [promotion gate](../src/mosamiat/modeling/compare.py) show candidate verification and selection against the incumbent and naive reference. |
| Forecast, Alert, Weather Report and Drift agents | **Implemented.** The [LangGraph](../src/mosamiat/agents/graph.py) has four logical responsibilities and a separate forecast-publication step. It checkpoints issues and records decisions. The [operations guide](forecast_agent.md) explains alert rules, report triggers and input/error drift. |
| Provider calls, failure records and team notification | **Partial.** Alerts and bulletins use rules and deterministic prose, so there are no LLM prompts or responses to audit. Node failures and drift decisions are recorded in the ledger or workflow logs. Dedicated team notification is not implemented in the checked-in workflow. [Operations](forecast_agent.md) |
| Deployed dashboard with agent activity | **Partial.** The dashboard provides the forecast, CSV export, alerts and bulletin. EDA is available in the repository. Dedicated dashboard panels for model explanations, drift metrics and failed agent calls are not present on this branch. [Dashboard guide](dashboard.md) · [EDA findings](eda_findings.md) |
| Model explainability | **Gap.** Feature definitions, results and error comparisons are documented. This branch does not include a SHAP/LIME or equivalent per-prediction explanation feature. [Model evaluation](model_evaluation.md) |
| Technical report and operating evidence | **Implemented.** The report covers data preparation, models, evaluation, agents, deployment, recovery and limitations. [Report (PDF)](Mosamiat_AI_Final_Project_Report.pdf) · [Evidence index](evidence/) |

## Reproduce and verify

### Check the dashboard and pipelines without credentials

From the repository root with Python 3.11, uv and Node.js installed:

```sh
uv sync --locked --extra dashboard --extra agents --extra storage --extra modeling --extra deep-learning
uv run --no-sync pytest -q tests/test_dashboard.py tests/test_collect.py tests/test_scheduled.py tests/test_forecast_agent.py tests/test_drift.py tests/test_registry.py
uv run --no-sync ruff check src tests streamlit_app.py
node --test dispatch/worker.test.mjs
```

The sync can download packages. The checks use local fixtures. The [dashboard workflow](../.github/workflows/dashboard.yml) and the `check` path of the [pipeline workflow](../.github/workflows/pipelines.yml) run these checks in GitHub Actions. The credentialed `hourly` and `daily` paths write to Hopsworks and are unnecessary for this review.

### Reproduce the September–October 2025 research benchmark

The following commands use **PowerShell**. The archive and rain-label steps call the public Open-Meteo APIs and write local files. The model commands consume those local files. If the data and verified rain labels already exist, start at the training commands. Provider archives may have been revised since the saved experiment. Use the [checked-in score CSV](evidence/model-scores-2025-sep-oct.csv) for the exact published values.

```powershell
uv sync --locked --extra analysis --extra modeling --extra deep-learning
uv run --no-sync python -m mosamiat.backfill --start 2025-09-01 --end 2025-10-31 --output data/backfill
$dataset = 'data/backfill/islamabad_f709810ebfa7d5a5/2025-09-01_2025-10-31'
$rain = 'data/era5-rain-2025-sep-oct.json'
$splits = @('--validation-start', '2025-10-07T14:00:00Z', '--test-start', '2025-10-19T19:00:00Z')

uv run --no-sync python -m mosamiat.modeling.rain_labels $dataset --output $rain
uv run --no-sync python -m mosamiat.eda.pipeline $dataset --output artifacts/eda-2025-sep-oct
uv run --no-sync mosamiat-classical $dataset --rain-labels $rain @splits --output artifacts/classical-2025-sep-oct
uv run --no-sync mosamiat-statistical $dataset @splits --output artifacts/statistical-2025-sep-oct
uv run --no-sync mosamiat-lstm $dataset --rain-labels $rain @splits --output artifacts/lstm-2025-sep-oct
uv run --no-sync python -m mosamiat.modeling.compare --classical artifacts/classical-2025-sep-oct --statistical artifacts/statistical-2025-sep-oct --lstm artifacts/lstm-2025-sep-oct --output artifacts/comparison-2025-sep-oct
```

If the backfill prints a different directory, use that directory for `$dataset`. Open `artifacts/comparison-2025-sep-oct/metrics.csv` for matched validation and test results, and its manifest for split dates and hashes. Runbooks for [EDA](eda.md), [Random Forest](classical.md), [SARIMAX](statistical.md) and [LSTM](deep_learning.md) describe the individual outputs.
