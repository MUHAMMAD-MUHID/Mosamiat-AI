# Mosamiat AI

**Hourly weather and air-quality forecasts for Islamabad, Pakistan.** Mosamiat AI produces eight forecast fields for each of the next 24 hours, verifies the published values in Hopsworks, and presents the forecast, alerts, and a weather bulletin in Streamlit.

[Live dashboard](https://mosamiat-ai.streamlit.app/) · [Evaluator guide](docs/evaluator_guide.md) · [Final project report (PDF)](docs/Mosamiat_AI_Final_Project_Report.pdf) · [GitHub Actions](https://github.com/MUHAMMAD-MUHID/Mosamiat-AI/actions/workflows/pipelines.yml)

## Review the project in five minutes

| Start here | What to verify |
| --- | --- |
| [Live dashboard](https://mosamiat-ai.streamlit.app/) | Check the issue time and freshness in **Overview**. Open **Hourly explorer**, select the 24-hour window, and export it to CSV. Review the alert evidence and bulletin timestamp. |
| [Saved forecast example](docs/evidence/) | Inspect a dated issue with 24 target hours, eight fields per hour, and model provenance. This example is available directly on GitHub if the live feed is delayed. |
| [Model results](docs/model_evaluation.md) | Compare seasonal naive, Random Forest, SARIMAX, and LSTM on matched validation and test hours. Download scores for each supported field and lead. |
| [Pipeline runs](https://github.com/MUHAMMAD-MUHID/Mosamiat-AI/actions/workflows/pipelines.yml) | Open a successful hourly run and look for `verified 192 forecast rows`. The [operations guide](docs/forecast_agent.md) explains the ledger and retry behavior. |
| [Evaluator guide](docs/evaluator_guide.md) | Follow the assignment-to-evidence checklist or reproduce the benchmark from a fresh clone. |

## What the forecast includes

The assignment's six metric groups map to eight fields because precipitation and wind each have two outputs.

| Group | Output and units |
| --- | --- |
| Air quality | US AQI |
| Temperature | Air temperature in °C |
| Precipitation | Preceding-hour precipitation in mm and probability of liquid rain (stored as 0–1, displayed as %) |
| Humidity | Relative humidity in % |
| UV | UV index |
| Wind | Speed in m/s and compass direction in degrees |

Each issue uses an hourly UTC reference time and forecasts lead hours **1–24**, giving **192 field/lead values**. It records the issue, target and source retrieval times. The dashboard displays times in Pakistan Standard Time (UTC+5). Details are in the [data dictionary](docs/data_dictionary.md) and [dashboard guide](docs/dashboard.md).

## How the system works

```mermaid
flowchart LR
    Sources["Open-Meteo weather and CAMS air quality"] --> Features["Validated hourly inputs and past-only features"]
    Features --> Forecast["Forecast · selected models and fallback"]
    Registry["Hopsworks Model Registry"] --> Forecast
    Forecast --> Ledger["Hopsworks forecast ledger · verified readback"]
    Ledger --> Agents["Alerts, bulletin and drift checks"]
    Ledger --> Dashboard["Streamlit dashboard"]
    Agents --> Dashboard
    History["Matured ERA5 and CAMS reference history"] --> Training["Daily or drift-triggered candidate training"]
    Agents -->|Drift request| Training
    Training -->|Registry verification and validation gate| Registry
```

| Layer | Implementation |
| --- | --- |
| Data | Align provider responses by UTC timestamp, preserve missing values and record source provenance. Transform preceding hours into lag, rolling and calendar features. [Collection](docs/data_collection.md) · [Features](docs/features.md) · [EDA](docs/eda_findings.md) |
| Models | Seasonal naive anchors comparison. Random Forest and LSTM cover all eight fields, with SARIMAX as a temperature and humidity comparator. [Designs and results](docs/model_evaluation.md) |
| Agents | LangGraph coordinates forecast publication, threshold alerts, the deterministic bulletin and drift decisions. A prepared issue can be replayed from the ledger. [Agent operations](docs/forecast_agent.md) |
| Automation | Cloudflare dispatches the hourly job at minute 12 UTC, with a GitHub backup at minute 27. The scheduled daily training job starts at 01:37 UTC. [Scheduler](dispatch/README.md) · [Workflow definition](.github/workflows/pipelines.yml) |

## What the results show

In the September–October 2025 benchmark, the 24-hour Random Forest AQI RMSE fell from **15.566 to 11.509** on validation, then from **12.682 to 12.631** on test. Seasonal naive beat the learned models on validation temperature at every lead. In the **December 2, 2026** evaluation snapshot, the 24-hour Random Forest temperature RMSE was **1.136°C vs 1.298°C** on validation and **1.073°C vs 1.529°C** on test. Each experiment compares models against the baseline in its own split. [Complete results and score files](docs/model_evaluation.md)

The benchmarks verify against retrospective provider references. The live feed uses provider forecast products, and forecast skill can change with season, lead time and weather conditions. The original rain holdouts had no positive rain events. Dashboard alerts are project guidance. [Evaluation limitations](docs/model_evaluation.md#interpretation-and-limitations)

## Run or verify locally

Use Python 3.11 and [uv](https://docs.astral.sh/uv/). Run from the repository root:

```sh
uv sync --locked --extra dashboard
uv run --no-sync pytest -q tests/test_dashboard.py
uv run --no-sync streamlit run streamlit_app.py
```

The dashboard tests use fixtures and exercise forecast verification, cached data and the interactive controls without Hopsworks credentials. To show a live forecast locally, configure the Hopsworks settings in [.env.example](.env.example). A fresh clone without credentials or a verified local checkpoint displays the unavailable state. [Full verification and benchmark commands](docs/evaluator_guide.md#reproduce-and-verify)

## Repository map

| Path | Contents |
| --- | --- |
| [src/mosamiat/](src/mosamiat/) | Collection, feature engineering, modeling, agents, storage and scheduling |
| [streamlit_app.py](streamlit_app.py) | Streamlit dashboard entry point |
| [configs/](configs/) | Islamabad location, feature definitions and drift profile |
| [notebooks/](notebooks/) | Raw data, weather and air-quality analysis |
| [tests/](tests/) | Tests for collection, modeling, registry, retries, drift and presentation |
| [docs/](docs/) | Final report, evaluator guide, evidence and technical runbooks |
| [dispatch/](dispatch/) | Cloudflare hourly scheduler and its tests |

Data attribution: Open-Meteo, ECMWF ERA5 and Copernicus CAMS. [Source definitions](docs/data_dictionary.md) · [Dashboard photo attribution](docs/dashboard.md)
