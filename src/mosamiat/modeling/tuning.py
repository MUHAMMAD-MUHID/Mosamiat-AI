"""Bounded hyperparameter search on the final year *inside* the training period."""

from dataclasses import asdict, replace

import numpy as np
import pandas as pd

from mosamiat.collect import CollectionError
from mosamiat.modeling.baseline import FORECAST_METRICS
from mosamiat.modeling.metrics import metrics


def verification_grid(index, start, end):
    # Every completed 24-hour label path, excluding the issue hour.
    issues = index[(index >= start) & (index < end - pd.Timedelta(hours=24))]
    targets = issues.repeat(24) + pd.to_timedelta(np.tile(np.arange(1, 25), len(issues)), unit="h")
    return issues, targets


def errors(values, rain, forecast):
    targets = pd.DatetimeIndex(forecast.target_at_utc)
    actual = values.reindex(targets)
    actual["rain_probability"] = rain.reindex(targets).to_numpy()
    actual["wind_direction_deg"] = actual.wind_direction_deg.where(actual.wind_speed_mps > 0)
    results = {}
    for field in FORECAST_METRICS:
        valid = actual[field].notna().to_numpy()
        key = {"rain_probability": "brier", "wind_direction_deg": "circular_mae_deg"}.get(
            field, "rmse"
        )
        results[field] = float(
            metrics(field, actual[field].to_numpy()[valid], forecast[field].to_numpy()[valid])[key]
        )
    return results


def select_forest(features, values, rain, end, warmup):
    from mosamiat.modeling.forest import PARAMETERS, fit

    start = end - pd.DateOffset(years=1)
    issues, _ = verification_grid(values.index, start, end)
    trials = []
    for depth, leaf, fraction in [(10, 3, 0.5), (14, 6, 0.35), (18, 12, 0.65)]:
        options = dict(
            PARAMETERS,
            n_estimators=24,
            max_depth=depth,
            min_samples_leaf=leaf,
            max_features=fraction,
            n_jobs=2,
        )
        print("Forest search", options, flush=True)
        model = fit(
            features,
            values,
            rain,
            start,
            warmup,
            parameters=dict.fromkeys(FORECAST_METRICS, options),
        )
        scores = errors(values, rain, model.predict(features.loc[issues]))
        trials.append(dict(options=options, errors=scores))
        del model
        print(scores, flush=True)
    selected = {}
    for field in FORECAST_METRICS:
        best = min(trials, key=lambda row: row["errors"][field])
        selected[field] = dict(best["options"], n_estimators=128)
    print("Refitting 128 trees per field", flush=True)
    return selected, dict(
        start=start.isoformat(), end=end.isoformat(), trials=trials, selected=selected
    )


def select_statistical(series):
    from mosamiat.modeling.statistical import fit, predict

    end = series.index[-1] + pd.Timedelta(hours=1)
    start = end - pd.DateOffset(years=1)
    issues, targets = verification_grid(series.index, start, end)
    keys = pd.MultiIndex.from_arrays(
        [issues.repeat(24), targets], names=["reference_at_utc", "target_at_utc"]
    )
    actual = series.reindex(targets).to_numpy()
    trials = []
    for annual in [False, True]:
        print(series.name, "annual harmonics", annual, flush=True)
        try:
            params = fit(series.loc[series.index < start], annual=annual)
            predicted = predict(series, keys, params).to_numpy()
            mask = np.isfinite(actual)
            score = metrics(series.name, actual[mask], predicted[mask])
            trials.append(dict(annual=annual, **score))
        except (CollectionError, np.linalg.LinAlgError) as exc:
            trials.append(dict(annual=annual, failure=str(exc)))
    for row in sorted((t for t in trials if "rmse" in t), key=lambda t: t["rmse"]):
        try:
            params = fit(series, annual=row["annual"])
            return params, dict(
                start=start.isoformat(), end=end.isoformat(), trials=trials, selected=row["annual"]
            )
        except (CollectionError, np.linalg.LinAlgError) as exc:
            row["refit_failure"] = str(exc)
    raise CollectionError(f"No converged SARIMAX fit for {series.name}: {trials}")


def select_lstm(values, rain, start, end, timezone):
    from mosamiat.modeling.lstm import Settings, fit

    issues, _ = verification_grid(values.index, start, end)
    trials = []
    for width, batch, rate in [(32, 64, 0.001), (64, 128, 0.002), (96, 128, 0.001)]:
        settings = Settings(
            hidden_size=width, batch_size=batch, learning_rate=rate, max_epochs=50, patience=7
        )
        print("LSTM search", settings, flush=True)
        model, history, epoch = fit(values, rain, start, end, timezone, settings)
        scores = errors(values, rain, model.predict(values.loc[values.index < end], issues))
        trials.append(
            dict(
                settings=asdict(settings),
                best_epoch=epoch,
                errors=scores,
                curve=history.reset_index().to_dict("records"),
            )
        )
        print("Best epoch", epoch, scores, flush=True)
    # Scale errors relative to the original width so AQI units cannot dominate.
    for trial in trials:
        trial["mean_relative_error"] = float(
            np.mean(
                [
                    value / max(trials[0]["errors"][field], 1e-8)
                    for field, value in trial["errors"].items()
                ]
            )
        )
    best = min(trials, key=lambda row: row["mean_relative_error"])
    chosen = replace(Settings(**best["settings"]), max_epochs=best["best_epoch"])
    print("Refitting LSTM", chosen, flush=True)
    model, history, epoch = fit(values, rain, start, end, timezone, chosen, refit=True)
    return (
        model,
        history,
        epoch,
        dict(start=start.isoformat(), end=end.isoformat(), trials=trials, selected=asdict(chosen)),
    )
