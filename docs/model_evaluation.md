# Islamabad forecast model comparison

This page documents two saved experiments. Each compares candidate forecasts against seasonal naive on the same eligible observations within that experiment. [Download scores for every lead and both splits](evidence/#model-evaluation).

This comparison supports the forecasting system and written report described on pages 13–16 of the SHINE Session 1 Data Science deck. Its six metric groups correspond to eight forecast fields here because precipitation includes amount and probability, and wind includes speed and direction.

## How to read the scores

- Split boundaries are chronological. Both the issue time and target time must be inside the evaluation split. Models are evaluated on shared case keys. [Case construction](../src/mosamiat/modeling/evaluate.py) · [Split rules](../src/mosamiat/modeling/splits.py)
- The seasonal baseline uses the most recent completed occurrence of the target's hour of day. At leads 1–23 this is target−24h. At lead 24 it is target−48h because target−24h equals the excluded issue hour. [Baseline code](../src/mosamiat/modeling/baseline.py)
- Lower error is better. Six continuous fields report RMSE, MAE and R². Wind direction uses mean absolute shortest-arc error. Rain probability uses Brier score against the binary event that archived ERA5 liquid rain exceeded 0 mm. [Scoring code](../src/mosamiat/modeling/metrics.py) · [Rain labels](../src/mosamiat/modeling/rain_labels.py)
- Random Forest fits one multi-output estimator per field. LSTM learns corrections to a seasonal path for the continuous and direction outputs and has a separate rain head. SARIMAX covers temperature and humidity using daily harmonics and AR(1) errors. [Random Forest](classical.md) · [LSTM](deep_learning.md) · [SARIMAX](statistical.md)

## September–October 2025 benchmark

All four approaches use the same Islamabad weather and air-quality snapshots from September and October 2025. Training ends on 7 October at 14:00 UTC, when validation begins. Testing begins on 19 October at 19:00 UTC. Each score below uses 269 paired forecasts with both the issue time and target time in the validation period. Lower scores indicate smaller errors. SARIMAX covers only temperature and relative humidity.

| Target and measure | Previous day | SARIMAX | Random Forest | LSTM |
| --- | ---: | ---: | ---: | ---: |
| US AQI, RMSE | 15.566 | — | **11.509** | 15.581 |
| Temperature, RMSE (°C) | **1.294** | 3.025 | 3.300 | 1.384 |
| Precipitation, RMSE (mm) | **0.1226** | — | 0.4534 | 0.1236 |
| Rain probability, Brier score | 0.0297 | — | 0.1691 | **0.0122** |
| Relative humidity, RMSE (percentage points) | **5.737** | 5.992 | 9.256 | 5.771 |
| UV index, RMSE | **0.2171** | — | 0.2466 | 0.2221 |
| Wind speed, RMSE (m/s) | 0.6819 | — | **0.6293** | 0.6819 |
| Wind direction, circular MAE (degrees) | 20.714 | — | 26.139 | **20.532** |

The validation AQI improvement from Random Forest was 4.057 US AQI units at lead 24. The test improvement narrowed to 0.051 units (12.631 vs 12.682). See the [original score CSV](evidence/model-scores-2025-sep-oct.csv) for all test results.

## Interpretation of the original benchmark

Use the previous-day forecast as the initial benchmark for each field and horizon. Compare candidates using validation RMSE for continuous values, circular mean absolute error for wind direction and Brier score for rain probability. Use the test period to describe how well the validation differences held up.

- **Temperature and precipitation amount.** The previous-day forecast had the lowest validation RMSE at every horizon for both fields. The precipitation result describes a dry validation period.
- **AQI and wind.** Random Forest is the leading 24-hour AQI candidate. Its 24-hour wind-speed advantage reversed on test. LSTM had the smallest wind-direction error at all 24 validation horizons, with a 0.182° advantage at 24 hours. Check these differences across more seasons before promoting a version for operational use.
- **Rain probability.** The primary validation and test periods contained zero liquid-rain events. On an earlier test window containing wet hours, the LSTM scored 0.0491 against 0.0496 for a constant probability estimated from training data. Defer rain-model promotion until an independent window includes both wet and dry hours.

The standalone LSTM also used validation loss for early stopping in this experiment.

## December 2, 2026 candidate evaluation

Daily evaluation version **2020261202** used a nominal fitting interval beginning April 30, 2025, UTC validation from October 30 through November 12, 2026, and test from November 13 through November 26, 2026. Automated LSTM checkpoint selection used a split inside the fitting interval. The table shows **validation / test** for each model at lead 24, with **312 scored cases** per supported field in each split. [Full score CSV](evidence/model-scores-2026-dec-02.csv) · [Training code](../src/mosamiat/modeling/training.py) · [LSTM split](../src/mosamiat/modeling/deep_learning.py)

| Field and measure | Seasonal naive | Random Forest | SARIMAX | LSTM |
| --- | ---: | ---: | ---: | ---: |
| US AQI, RMSE | 27.828 / 23.421 | 21.798 / 15.381 | — | 22.203 / 19.231 |
| Temperature, RMSE (°C) | 1.298 / 1.529 | 1.136 / 1.073 | 1.834 / 2.682 | 1.385 / 1.643 |
| Precipitation, RMSE (mm) | 0.2950 / 0.3796 | 0.2951 / 0.1623 | — | 0.3025 / 0.2216 |
| Rain probability, Brier | 0.0577 / 0.1058 | 0.0630 / 0.0205 | — | 0.0555 / 0.0231 |
| Relative humidity, RMSE (percentage points) | 7.222 / 7.751 | 5.828 / 5.381 | 7.411 / 7.604 | 7.957 / 7.615 |
| UV index, RMSE | 0.2805 / 0.2788 | 0.4416 / 0.2952 | — | 0.2720 / 0.3041 |
| Wind speed, RMSE (m/s) | 0.8015 / 0.8016 | 0.6413 / 0.5510 | — | 0.7800 / 0.7665 |
| Wind direction, circular MAE (degrees) | 27.615 / 29.990 | 19.397 / 17.371 | — | 28.132 / 28.223 |

RF improved over seasonal naive on AQI, temperature, humidity, wind speed and wind direction in both splits at this lead. LSTM's UV improvement reversed on test. Precipitation RF improved on test after a slight loss on validation. The latter two examples show why a single split is insufficient to establish a durable gain.

## Interpretation and limitations

- These evaluations score against retrospective Open-Meteo ERA5 and CAMS reference products. Live inputs come from the provider's forecast feeds, so the archived benchmark does not establish live skill against station observations. [Source definitions](data_dictionary.md) · [Inference input contract](../src/mosamiat/modeling/inference.py)
- The 2025 and 2026 experiments use different fitting and holdout dates. Compare models within each experiment. The benchmark snapshots do not identify the current serving model for every field and lead.
- Forecasts and verification errors at nearby times can be dependent. The current production gate checks paired count, coverage and improvement on validation. It does not calculate confidence intervals or account for multiple comparisons. [Gate implementation](../src/mosamiat/modeling/compare.py)
- In a real promotion run, a challenger needs at least 48 finite paired cases, coverage of at least 95% of eligible cases, and at least a 1% improvement over both incumbent and seasonal naive. Rain also needs at least five cases of each class. Test scores report generalization on the saved split. [Promotion and registry flow](forecast_agent.md#training-verification)

## Historical registry verification

On 23 November 2026, the Islamabad Random Forest was registered as `mosamiat_islamabad_random_forest`, version **1**. Its registry entry contains the fitted model, the evaluation manifest with the ordered feature names, and the per-horizon scores. For the issue time of 7 October 2025 at 14:00 UTC, the downloaded model reproduced all 192 local forecast values exactly across 24 hours and eight fields. The [current selection code](../src/mosamiat/modeling/inference.py) reads the latest serving policy and applies its field/lead assignments over the original fallback.

The following maintainer command can write to Hopsworks. Reviewers can inspect the saved tables or reproduce the local comparison below without registry access. Changed evaluations require a new version number. [Hopsworks model registration guide](https://docs.hopsworks.ai/4.8/user_guides/mlops/registry/frameworks/python/)

```powershell
& ./.venv/Scripts/python.exe -m mosamiat.modeling.registry artifacts/classical-2025-sep-oct --features data/features-2025-sep-oct --version 1
```

An inference caller can load the verified version with the recorded manifest checksum. Pass a DataFrame of engineered features indexed by UTC issue hour to `model.predict`. The output identifies the issue time, horizon and target time for each row.

```python
from mosamiat.modeling.registry import load_version
from mosamiat.storage import connect_project

model = load_version(
    connect_project().get_model_registry(),
    "mosamiat_islamabad_random_forest",
    1,
    "1487f5d407c6a4df2c6f5af7e5abd99d9a7abeebd04fb2b6d4b81cfe415ac726",
)
```

## Reproduce all horizons

From the repository root, run this command after generating the three evaluation directories. It verifies the input file hashes and checks that the runs share source snapshots, split boundaries, timestamps, labels, eligibility and baseline predictions before calculating scores.

```powershell
& ./.venv/Scripts/python.exe -m mosamiat.modeling.compare --classical artifacts/classical-2025-sep-oct --statistical artifacts/statistical-2025-sep-oct --lstm artifacts/lstm-2025-sep-oct --output artifacts/comparison-2025-sep-oct
```

The output directory contains `metrics.csv` with validation and test scores, case counts and horizons for each model and field, and `manifest.json` with the source provenance, split boundaries and file hashes. The CSV includes MAE and R² for continuous values. R² is undefined when the reference values are constant.
