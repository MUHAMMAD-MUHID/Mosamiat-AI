"""Presentation scales and summaries derived from published hourly values."""

from math import floor

AQI = (
    (50, "Good", "#00e400"),
    (100, "Moderate", "#ffff00"),
    (150, "Unhealthy for sensitive groups", "#ff7e00"),
    (200, "Unhealthy", "#ff0000"),
    (300, "Very unhealthy", "#8f3f97"),
    (float("inf"), "Hazardous", "#7e0023"),
)
UV = (
    (2, "Low", "#53bd55"),
    (5, "Moderate", "#ffdf42"),
    (7, "High", "#ff921f"),
    (10, "Very high", "#e84448"),
    (float("inf"), "Extreme", "#a06bc4"),
)
FLAT_RAIN = "Climatology estimate, no timing signal"


def category(metric, value):
    scale = AQI if metric == "aqi_value" else UV
    return next((name, color) for limit, name, color in scale if floor(value + 0.5) <= limit)


def flat_rain(hours):
    return hours.rain_probability.round(4).nunique() <= 1


def temperature_band(celsius):
    if celsius < 12:
        return "Cold", "#67b7ff"
    if celsius < 18:
        return "Cool", "#22d3ee"
    if celsius <= 26:
        return "Mild", "#a3e635"
    if celsius <= 32:
        return "Warm", "#fbbf24"
    return "Hot", "#f47270"


def delta(metric, value, previous):
    change = value - previous
    return (change + 180) % 360 - 180 if metric == "wind_direction_deg" else change


def delta_text(change, unit):
    return (
        f"{'▲' if change > 0 else '▼'} {abs(change):.1f} {unit}"
        if abs(change) >= 0.05
        else "Steady"
    )


def window_scores(hours):
    # Compare consecutive pairs using a dimensionless relative score.
    discomfort = (18 - hours.temperature_c).clip(lower=0) + (hours.temperature_c - 26).clip(lower=0)
    score = hours.aqi_value / 50 + hours.uv_index / 3 + discomfort / 5
    return score.rolling(2).mean().dropna()
