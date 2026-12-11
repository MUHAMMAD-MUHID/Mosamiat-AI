# Mosamiat AI

An hourly weather and air-quality forecast for Islamabad. Each issue covers 24 hours and eight fields. The dashboard shows when the forecast was issued, which hours it covers in Pakistan time, and whether the data is current.

**[Open the weather dashboard](https://mosamiat-ai.streamlit.app/)** · [Read the final project report (PDF)](docs/Mosamiat_AI_Final_Project_Report.pdf) · [Download the project assessment](docs/Mosamiat-Assessment.docx) · [Check pipeline runs](../../actions/workflows/pipelines.yml)

## Assessment walkthrough

1. Open the dashboard and check the issue time. Explore temperature and rain across the forecast window, then inspect a bulletin and its supporting alerts.
2. Read the [model comparison](docs/model_evaluation.md) for validation periods, field-specific metrics and the limits of the rain evaluation.
3. Inspect a completed hourly run. The publication check reads back the feature row and 192 forecast values. The [forecast operations guide](docs/forecast_agent.md) explains retries and recovery.
4. Use the Word report for the problem definition, service design, evaluation, known gaps and acceptance criteria.

## How a forecast reaches the dashboard

| Stage | Responsibility | Implementation |
| --- | --- | --- |
| Collection | Retrieve aligned Open-Meteo weather and CAMS air-quality data in UTC | [Collector](docs/data_collection.md) |
| Inference | Build past-only features and select a model for each field and lead time | [Features](docs/features.md) and [evaluation](docs/model_evaluation.md) |
| Publication | Save an immutable issue, verify remote values, evaluate alerts and drift | [Forecast agent](docs/forecast_agent.md) |
| Scheduling | Dispatch hourly from Cloudflare, use a GitHub backup schedule and run daily training | [Worker setup](dispatch/README.md) |
| Presentation | Read the latest verified issue, render it in Pakistan time and label cached data | [Dashboard guide](docs/dashboard.md) |

## Run locally

Use Python 3.11 and uv. From the repository root:

```sh
uv sync --locked --extra dashboard
uv run --no-sync streamlit run streamlit_app.py
```

For a live forecast, configure the Hopsworks host, project and API key from [.env.example](.env.example) in your local environment or hosting secrets. A new installation without credentials or a verified local checkpoint displays the unavailable state. The dashboard refreshes its data every five minutes while open.

## Build and test

```sh
uv sync --locked --extra dashboard
uv run --no-sync pytest -q tests/test_dashboard.py
uv run --no-sync ruff check src tests streamlit_app.py
node --test dispatch/worker.test.mjs
```

The dashboard check exercises a locked installation and fixture-backed Streamlit interactions. Production workers install the additional model and storage dependencies specified in the [pipeline workflow](.github/workflows/pipelines.yml).

## Project map

- [Source](src/mosamiat/) contains collection, feature engineering, modeling and forecast publication.
- [Configuration](configs/) defines the city, feature set and drift profile.
- [Notebooks](notebooks/) and [EDA findings](docs/eda_findings.md) document the historical reference data.
- [Tests](tests/) cover inputs, forecasts, storage, dashboard behavior and recovery.

## Interpretation

Weather and air quality are modeled estimates. The historical evaluation uses ERA5 and CAMS references. Validation performance varies by field, horizon and season. Rain probability is especially sensitive to the number of wet hours in the evaluation window. Project alerts are advisory. See the [data dictionary](docs/data_dictionary.md) and [model evaluation](docs/model_evaluation.md) for definitions and limitations.
