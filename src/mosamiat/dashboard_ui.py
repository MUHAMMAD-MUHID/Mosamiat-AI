"""Presentation for the verified forecast, independent of its storage and alert rules."""

import re
from base64 import b64encode
from functools import lru_cache
from html import escape
from math import exp
from pathlib import Path

import pandas as pd
import streamlit as st

from mosamiat.collect import City
from mosamiat.dashboard import FIELDS
from mosamiat.dashboard_chart import label, trend
from mosamiat.ui.bulletin import display_report, key_stats, pdf_bytes
from mosamiat.ui.metrics import (
    AQI,
    FLAT_RAIN,
    UV,
    category,
    delta,
    delta_text,
    flat_rain,
    temperature_band,
    window_scores,
)

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "assets"
CITY = City.load(ROOT / "configs/city.toml")

PRECISION = {"aqi_value": 0, "rain_probability": 0, "humidity_pct": 0, "wind_direction_deg": 0}
ICONS = {
    "temperature_c": "device_thermostat",
    "aqi_value": "air",
    "precipitation_mm": "rainy",
    "rain_probability": "water_drop",
    "humidity_pct": "humidity_percentage",
    "uv_index": "light_mode",
    "wind_speed_mps": "airwave",
    "wind_direction_deg": "explore",
}


def stamp(time):
    return time.strftime("%d %b %Y, %H:%M PKT")


def local(time):
    return pd.Timestamp(time).tz_convert(CITY.timezone)


@st.cache_data(max_entries=32, show_spinner=False)
def display_units(hours, temperature, wind):
    converted = hours.copy()
    units = {key: unit for key, (_, unit) in FIELDS.items()}
    if temperature == "°F":
        converted["temperature_c"] = converted.temperature_c * 1.8 + 32
    converted["wind_speed_mps"] *= {"m/s": 1, "km/h": 3.6, "mph": 2.236936292}[wind]
    units.update(temperature_c=temperature, wind_speed_mps=wind)
    return converted, units


def pretty(metric, value, units):
    unit = units[metric]
    number = f"{value:.{PRECISION.get(metric, 1)}f}"
    if metric == "uv_index":
        return number
    return number + ("" if unit in {"%", "°"} else " ") + unit


def icon(name):
    return f'<span class="weather-icon" aria-hidden="true">{name}</span>'


def masthead(refresh):
    with st.container(
        key="masthead",
        horizontal=True,
        horizontal_alignment="distribute",
        vertical_alignment="center",
    ):
        st.html(
            '<div class="mast"><span class="insignia" aria-hidden="true"></span>'
            "<div><strong>Mosamiat</strong><small>Islamabad forecast desk</small></div></div>",
            width="content",
        )
        with st.popover("Desk settings", icon=":material/tune:"):
            temperature = st.radio("Temperature unit", ["°C", "°F"], horizontal=True)
            wind = st.radio("Wind speed unit", ["m/s", "km/h", "mph"], horizontal=True)
            if st.button("Refresh forecast", icon=":material/refresh:", width="stretch"):
                refresh()
            st.caption("Choose Light, Dark or System in the top-right menu.")
    return temperature, wind


def readiness(outlook, source, now):
    hour = now.floor("h")
    expired = hour > outlook.hours.index[-1]
    late = hour > outlook.issued.floor("h") + pd.Timedelta(hours=1)
    status = (
        "Forecast period ended" if expired else "Update overdue" if late else "Verified forecast"
    )
    indicator = "aged" if expired or late else "verified"
    st.html(
        f'<div class="statusline"><strong class="status-chip {indicator}">{status}</strong>'
        f"<span>Issued {stamp(outlook.issued)}</span>"
        f'<span class="status-source">{escape(source)}</span></div>'
    )
    if expired:
        elapsed = int(
            (now - (outlook.hours.index[-1] + pd.Timedelta(hours=1))).total_seconds() // 3600
        )
        age = f"{elapsed}h ago" if elapsed else "less than an hour ago"
        st.info(f"Forecast ended {age}, showing last published forecast.")
    return status, expired


@lru_cache(maxsize=1)
def city_photo():
    data = b64encode((ASSETS / "islamabad-dusk.webp").read_bytes()).decode("ascii")
    return f"data:image/webp;base64,{data}"


def alert_status(alert, now):
    hour = now.floor("h")
    if local(alert["first"]) > hour:
        return "Upcoming"
    if local(alert["last"]) < hour:
        return "Ended"
    return "Active"


def hero(hours, units, focus, expired):
    hour = hours.loc[focus]
    if hour.precipitation_mm > 0:
        mood, condition = "rain", "Precipitation forecast"
    else:
        if 6 <= focus.hour < 9 or 16 <= focus.hour < 19:
            mood = "gold"
        else:
            mood = "day" if 9 <= focus.hour < 16 else "night"
        condition = "No measurable precipitation forecast"
    temperature = units["temperature_c"]
    low = pretty("temperature_c", hours.temperature_c.min(), units)
    high = pretty("temperature_c", hours.temperature_c.max(), units)
    context = "Last forecast hour" if expired else "Forecast for"
    st.html(f"""
    <section class="weather-hero {mood} {"expired" if expired else ""}" style="--city-photo:url({city_photo()})" aria-labelledby="forecast-city">
      <div class="hero-main">
        <div class="hero-location">{icon("location_on")} Pakistan / 24-hour forecast</div>
        <h1 id="forecast-city">{escape(CITY.name)}</h1>
        <div class="hero-reading">{hour.temperature_c:.1f}<span>{temperature}</span></div>
        <p class="hero-condition">{condition}</p>
        <p class="hero-time">{context} {focus:%a, %d %b at %H:%M} PKT</p>
      </div>
      <div class="hero-side">
        <dl class="hero-range">
          <div><dt>24-hour low</dt><dd>{low}</dd></div>
          <div><dt>24-hour high</dt><dd>{high}</dd></div>
          <div><dt>24-hour precipitation</dt><dd>{pretty("precipitation_mm", hours.precipitation_mm.sum(), units)}</dd></div>
        </dl>
        <span class="photo-caption">Islamabad from the Margalla Hills</span>
      </div>
    </section>
    """)


def compass(value):
    return ("N", "NE", "E", "SE", "S", "SW", "W", "NW")[int((value + 22.5) // 45) % 8]


def sparkline(values, color, temperatures=None):
    low, high = values.min(), values.max()
    points = [
        (
            i * 180 / max(1, len(values) - 1),
            30 - 25 * (v - low) / (high - low) if high > low else 18,
        )
        for i, v in enumerate(values)
    ]
    path = f"M 0 {points[0][1]:.1f}"
    for (x0, y0), (x1, y1) in zip(points, points[1:], strict=False):
        mid = (x0 + x1) / 2
        path += f" C {mid:.1f} {y0:.1f} {mid:.1f} {y1:.1f} {x1:.1f} {y1:.1f}"
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 180 36" preserveAspectRatio="none">
    <defs><linearGradient id="g" x2="0" y2="1" gradientUnits="objectBoundingBox">
    <stop stop-color="{color}" stop-opacity=".5"/><stop offset="1" stop-color="{color}" stop-opacity="0"/></linearGradient></defs>
    <path d="{path} L180 36 H0 Z" fill="url(#g)"/><path d="{path}" fill="none" vector-effect="non-scaling-stroke" stroke="{color}" stroke-width="2"/></svg>"""
    mask = b64encode(svg.encode()).decode()
    fill = ""
    if temperatures is not None:
        stops = [temperature_band(temp)[1] for temp in temperatures]
        light = [f"color-mix(in srgb,{stop} 55%,#13213a)" for stop in stops]
        fill = (
            "background:linear-gradient(90deg,"
            + ",".join(
                f"light-dark({deep},{bright})" for deep, bright in zip(light, stops, strict=True)
            )
            + ");"
        )
    return f'<span class="signal" aria-hidden="true" style="{fill}mask-image:url(data:image/svg+xml;base64,{mask})"></span>'


def semantic_chip(metric, value):
    name, color = category(metric, value)
    return f'<span class="chip" style="border-left:5px solid {color}">{name}</span>'


def metric_grid(hours, units, focus, raw):
    hour = hours.loc[focus]
    prior = hours.index.get_loc(focus) - 1
    tiles = []
    for key in FIELDS:
        value = hour[key]
        color = {
            "humidity_pct": "#8b5cf6",
            "precipitation_mm": "#22d3ee",
            "wind_speed_mps": "#a3e635",
            "wind_direction_deg": "#22d3ee",
            "rain_probability": "#60a5fa",
        }.get(key)
        state = {
            "humidity_pct": "Relative humidity",
            "precipitation_mm": "Hourly total",
            "wind_speed_mps": "Wind speed",
            "wind_direction_deg": compass(value),
            "rain_probability": "Hourly chance",
        }.get(key)
        if key in ("aqi_value", "uv_index"):
            state, color = category(key, value)
        elif key == "temperature_c":
            state, color = temperature_band(raw.at[focus, key])
        chart = sparkline(hours[key], color, raw.temperature_c if key == "temperature_c" else None)
        if key in ("aqi_value", "uv_index", "wind_direction_deg"):
            if key == "wind_direction_deg":
                symbol = (
                    f'<b class="bearing-arrow" style="transform:rotate({value}deg)">↑</b>'
                    '<i class="north">N</i><i class="east">E</i><i class="south">S</i><i class="west">W</i>'
                )
                arc = f"conic-gradient(from {value - 10}deg,{color} 20deg,var(--edge) 20deg)"
            else:
                limit, sweep = (500, 360) if key == "aqi_value" else (11, 180)
                end = max(0, min(value / limit, 1)) * sweep
                arc = f"conic-gradient(from -90deg,{color} {end}deg,var(--edge) {end}deg {sweep}deg,transparent {sweep}deg)"
                symbol = icon(ICONS[key])
            chart = (
                f'<div class="instrument" style="background:{arc}"><span>{symbol}</span></div>'
                + (chart if key != "wind_direction_deg" else "")
            )
        flat = key == "rain_probability" and flat_rain(hours)
        if flat:
            state, chart = FLAT_RAIN, ""
        diff = (
            delta_text(delta(key, value, hours[key].iloc[prior]), units[key]) + " vs prior hour"
            if prior >= 0
            else "First forecast hour"
        )
        tiles.append(f"""<div class="metric-tile {key}" style="--metric-color:{color}">
        <dt>{icon(ICONS[key])}{label(key)}</dt><dd>{pretty(key, value, units)}</dd>
        <dd><span class="chip {"flat-estimate" if flat else ""}" style="border-left:4px solid {color}">{state}</span></dd>
        <dd>{chart}</dd><dd class="metric-detail">{diff}</dd></div>""")
    st.html(f'<dl class="metric-grid">{"".join(tiles)}</dl>')


def outdoor_summary(raw, focus, expired, units):
    row = raw.loc[focus]
    vapor = (
        row.humidity_pct
        / 100
        * 6.105
        * exp(17.27 * row.temperature_c / (237.7 + row.temperature_c))
    )
    apparent_c = row.temperature_c + 0.33 * vapor - 0.70 * row.wind_speed_mps - 4
    apparent = pretty("temperature_c", evidence_value("temperature_c", apparent_c, units), units)
    feel = temperature_band(row.temperature_c)[0]
    wet = "wet" if row.precipitation_mm > 0 else "dry"
    quality = category("aqi_value", row.aqi_value)[0]
    st.subheader(f"{feel} and {wet}. Air quality is {quality.lower()}.")
    eligible = raw if expired else raw.loc[focus:]
    scores = window_scores(eligible)

    def period(end):
        start = end - pd.Timedelta(hours=1)
        return f"{start:%d %b %H:%M} – {end + pd.Timedelta(hours=1):%H:%M} PKT"

    if scores.empty:
        windows = "One forecast hour remains."
    elif scores.max() == scores.min():
        windows = "All two-hour windows rank equally."
    else:
        windows = f"<b>{period(scores.idxmin())}</b><br>Least favorable · {period(scores.idxmax())}"
    st.html(f"""<div class="summary-grid"><article><h3>Best time outside</h3><p>{windows}</p>
    <small>{"Archived forecast" if expired else "Remaining forecast"} · Relative ranking by AQI, UV and temperature.</small></article>
    <article><h3>Comfort outlook</h3><p><b>Feels like {apparent} in shade</b></p>
    <small>{row.humidity_pct:.0f}% humidity. Wind from {compass(row.wind_direction_deg)}.</small></article></div>""")


def insights(hours, units):
    choices = (
        ("Warmest hour", "temperature_c", "max"),
        ("Coolest hour", "temperature_c", "min"),
        ("Highest AQI", "aqi_value", "max"),
        ("Peak rain chance", "rain_probability", "max"),
        ("Strongest wind", "wind_speed_mps", "max"),
        ("Highest UV index", "uv_index", "max"),
    )
    items = []
    for name, field, extreme in choices:
        series = hours[field]
        if field == "rain_probability" and flat_rain(hours):
            continue
        peak = series.max() if extreme == "max" else series.min()
        times = series.index[series.eq(peak)]
        if len(times) == len(series):
            time_label = "Same across all 24 hours"
        else:
            time_label = f"{times[0]:%d %b, %H:%M} PKT"
            if len(times) > 1:
                time_label += f" and {len(times) - 1} more"
        items.append(
            f"<div><dt>{name}</dt><dd>{pretty(field, peak, units)} {semantic_chip(field, peak) if field in ('aqi_value', 'uv_index') else ''}</dd>"
            f'<dd class="insight-time">{time_label}</dd></div>'
        )
    st.html(f'<dl class="insight-grid">{"".join(items)}</dl>')


def overview(outlook, hours, units, now, status, expired):
    available = hours.index[hours.index >= now.floor("h")]
    focus = available[0] if len(available) else hours.index[-1]
    hero(hours, units, focus, expired)
    outdoor_summary(outlook.hours, focus, expired, units)
    st.subheader("At the forecast hour")
    st.caption(
        f"{focus:%a %d %b, %H:%M} PKT. Mini charts show each metric’s shape over the 24-hour window."
    )
    metric_grid(hours, units, focus, outlook.hours)
    with st.popover("Metric guide", icon=":material/info:"):
        st.markdown(
            "**Air quality** uses US AQI categories. **UV exposure** uses the UV index. Both scales increase with exposure."
        )
        st.markdown(
            "**Feels like** estimates apparent temperature in shade from temperature, humidity and wind. "
            "**Best time outside** compares consecutive two-hour windows. The score adds AQI / 50, UV / 3 "
            "and one point for every 5 °C outside 18–26 °C. Lower scores rank first."
        )
        st.markdown(
            "[AQI categories](https://www.airnow.gov/aqi/aqi-basics/) · [UV categories](https://www.epa.gov/sunsafety/uv-index-scale-0)"
        )

    st.subheader("24-hour insights")
    st.caption(f"{stamp(hours.index[0])} – {stamp(hours.index[-1])}")
    insights(hours, units)

    pending = [alert for alert in outlook.alerts if alert_status(alert, now) != "Ended"]
    if pending:
        alert = min(
            pending,
            key=lambda item: (
                alert_status(item, now) != "Active",
                item["severity"] != "elevated",
                item["first"],
            ),
        )
        note = (
            f"{alert_status(alert, now)} · {alert['label']} · "
            f"{stamp(local(alert['first']))} to {stamp(local(alert['last']))}"
        )
    elif outlook.alerts:
        note = f"All {len(outlook.alerts)} forecast alert periods have ended."
    else:
        note = "No alert thresholds crossed in this outlook."
    st.html(
        f'<div class="outlook-notice">{icon("notifications")}'
        f"<div><strong>Forecast alerts</strong><p>{escape(note)}</p></div></div>"
    )

    overview_trend(hours, units)

    with st.expander("Copy forecast summary", icon=":material/content_copy:"):
        st.code(
            f"{CITY.name}, Pakistan | {status}\n"
            f"Issued {stamp(outlook.issued)}\n"
            f"Forecast for {stamp(focus)} | {pretty('temperature_c', hours.at[focus, 'temperature_c'], units)}\n"
            f"24-hour low {pretty('temperature_c', hours.temperature_c.min(), units)} | "
            f"High {pretty('temperature_c', hours.temperature_c.max(), units)}\n{note}",
            language=None,
            wrap_lines=True,
        )


def chart_fields(hours):
    return [key for key in FIELDS if key != "rain_probability" or not flat_rain(hours)]


@st.fragment
def overview_trend(hours, units):
    with st.container(border=True, key="panel_trend"):
        st.subheader("Forecast trend")
        choices = chart_fields(hours)
        left, right = st.columns(2)
        metric = left.selectbox("Left axis", choices, format_func=label)
        overlay = right.selectbox(
            "Right axis",
            [None] + [k for k in choices if k != metric],
            index=1,
            format_func=lambda k: label(k) if k else "Off",
        )
        trend(hours, metric, units, overlay)
        st.caption("Shaded hours span 18:00–06:00 PKT. The dashed overlay uses the right axis.")


@st.fragment
def explorer(hours, units):
    st.subheader("Hourly explorer")
    st.caption("Explore the first 6, 12 or 24 hours of the forecast in Pakistan time (UTC+5).")
    with st.container(border=True, key="panel_hourly"):
        count = st.segmented_control(
            "Forecast window",
            [6, 12, 24],
            format_func=lambda x: f"{x} h",
            default=24,
            selection_mode="single",
            required=True,
        )
        window = hours.iloc[:count]
        st.caption(f"{stamp(window.index[0])} – {stamp(window.index[-1])}")
        selected = st.pills(
            "Chart metrics",
            chart_fields(hours),
            default=["temperature_c"],
            format_func=label,
            selection_mode="multi",
            key="hourly_metrics",
        )
        bounds = window.index.strftime("%d %b %H:%M").tolist()
        start, end = st.select_slider(
            "Chart range (PKT)", options=bounds, value=(bounds[0], bounds[-1])
        )
        zoom = window.iloc[bounds.index(start) : bounds.index(end) + 1]
        for pos in range(0, len(selected), 2):
            pair = selected[pos : pos + 2]
            trend(zoom, pair[0], units, pair[1] if len(pair) > 1 else None)
        if not selected:
            st.caption("Select a metric to plot.")
        if flat_rain(hours):
            st.caption(
                f"Rain chance · {pretty('rain_probability', hours.rain_probability.iloc[0], units)} · {FLAT_RAIN}"
            )

        table = window.rename(columns={k: f"{label(k)} ({units[k]})" for k in FIELDS})
        table.insert(0, "Forecast hour (PKT)", window.index.strftime("%Y-%m-%d %H:%M"))
        numeric = {
            f"{label(k)} ({units[k]})": st.column_config.NumberColumn(
                format=f"%.{PRECISION.get(k, 1)}f"
            )
            for k in FIELDS
        }
        humidity = f"{label('humidity_pct')} (%)"
        numeric[humidity] = st.column_config.ProgressColumn(
            min_value=0, max_value=100, format="%.0f%%"
        )
        for key, name, symbols in [
            ("aqi_value", "Air quality category", "🟢🟡🟠🔴🟣🟤"),
            ("uv_index", "UV exposure", "🟢🟡🟠🔴🟣"),
        ]:
            marks = {
                entry[1]: mark
                for entry, mark in zip(AQI if key == "aqi_value" else UV, symbols, strict=True)
            }
            names = window[key].map(lambda v, k=key: category(k, v)[0])
            table.insert(
                table.columns.get_loc(f"{label(key)} ({units[key]})") + 1,
                name,
                names.map(marks) + " " + names,
            )
        st.dataframe(
            table,
            column_config={
                "Forecast hour (PKT)": st.column_config.TextColumn(pinned=True),
                **numeric,
            },
            hide_index=True,
            width="stretch",
            height=min(345, 36 * (count + 1) + 4),
        )
        st.download_button(
            "Download hourly CSV",
            table.to_csv(index=False).encode(),
            file_name=f"{CITY.city_id}-{window.index[0]:%Y%m%d-%H%M}-{count}h.csv",
            mime="text/csv",
            icon=":material/download:",
            on_click="ignore",
        )
    with st.container(border=True, key="panel_compare"):
        st.subheader("Compare two hours")
        times = hours.index.strftime("%a %d %b · %H:%M PKT").tolist()
        a, b = st.columns(2)
        first = a.selectbox("First hour", times, key="first_hour")
        second = b.selectbox("Second hour", times, index=12, key="second_hour")
        if first == second:
            st.caption("Both selections refer to the same forecast hour.")
        first_row = hours.iloc[times.index(first)]
        for col, time in ((a, first), (b, second)):
            row = hours.iloc[times.index(time)]
            lines = []
            for key in FIELDS:
                chip = semantic_chip(key, row[key]) if key in ("aqi_value", "uv_index") else ""
                diff = delta(key, row[key], first_row[key])
                change = delta_text(diff, units[key])
                marker = "#22d3ee" if diff < 0 else "#f472b6" if diff > 0 else "currentColor"
                detail = (
                    f'<small style="border-right:3px solid {marker};padding-right:.4rem">{change}</small>'
                    if col is b
                    else ""
                )
                lines.append(
                    f"<div><dt>{label(key)}</dt><dd>{pretty(key, row[key], units)} {chip}{detail}</dd></div>"
                )
            col.html(f'<section class="compare"><h3>{time}</h3><dl>{"".join(lines)}</dl></section>')


@st.fragment
def alert_center(outlook, now, hours, units):
    st.subheader("Alert center")
    st.caption("Forecast threshold crossings and the guidance published for each period.")
    stage, level, person = st.columns(3)
    period = stage.pills(
        "Alert status",
        ["All periods", "Active", "Upcoming", "Ended"],
        default="All periods",
        required=True,
    )
    severity = level.pills(
        "Severity", ["All levels", "Advisory", "Elevated"], default="All levels", required=True
    )
    audience = person.pills(
        "Guidance for",
        ["General public", "Sensitive groups", "Outdoor workers"],
        default="General public",
        required=True,
    )
    group = {
        "General public": "public",
        "Sensitive groups": "sensitive",
        "Outdoor workers": "workers",
    }[audience]
    matches = [
        a
        for a in outlook.alerts
        if (period == "All periods" or alert_status(a, now) == period)
        and (severity == "All levels" or a["severity"].title() == severity)
    ]
    if not matches:
        st.info(
            "No alerts match these filters."
            if outlook.alerts
            else "No alert thresholds were crossed in this forecast."
        )
    order = {"Active": 0, "Upcoming": 1, "Ended": 2}
    matches.sort(
        key=lambda alert: (
            order[alert_status(alert, now)],
            alert["severity"] != "elevated",
            alert["first"],
        )
    )
    origin = hours.index[0]
    end = hours.index[-1] + pd.Timedelta(hours=1)
    tracks = []
    for alert in matches:
        start, stop = local(alert["first"]), local(alert["last"]) + pd.Timedelta(hours=1)
        offset = max(0, min(100, 100 * (start - origin) / (end - origin)))
        width = max(0, min(100 - offset, 100 * (stop - start) / (end - origin)))
        color = "#f472b6" if alert["severity"] == "elevated" else "#fbbf24"
        tracks.append(
            f"<div>{escape(alert['label'])} · {alert['severity'].title()} · {start:%H:%M}–{stop:%H:%M}</div>"
            f'<div class="track"><i style="margin-left:{offset}%;width:{width}%;background:{color}"></i></div>'
        )
    if tracks:
        st.html(
            f'<section class="timeline"><h3>24-hour alert timeline</h3>{"".join(tracks)}'
            f'<small class="axis"><span>{origin:%d %b %H:%M}</span><span>{end:%d %b %H:%M} PKT</span></small></section>'
        )
    for i, a in enumerate(matches):
        with st.container(border=True, key=f"panel_alert_{i}"):
            state = alert_status(a, now)
            boundary = (
                local(a["first"])
                if state == "Upcoming"
                else local(a["last"]) + pd.Timedelta(hours=1)
            )
            remaining = max(1, round((boundary - now).total_seconds() / 60))
            countdown = (
                state
                if state == "Ended"
                else f"{state} · {'starts' if state == 'Upcoming' else 'ends'} in {remaining // 60}h {remaining % 60}m"
            )
            severity_name = escape(a["severity"])
            st.html(
                f'<div class="alert-row">{icon(ICONS[a["metric"]])}'
                f'<h3 class="alert-title">{escape(a["label"])}</h3>'
                f'<span class="tag {severity_name}">{severity_name.title()}</span>'
                f'<span class="tag">{countdown}</span></div>'
            )
            st.caption(f"{stamp(local(a['first']))} – {stamp(local(a['last']))}")
            st.write(a[group])
            with st.expander("Forecast evidence", icon=":material/analytics:"):
                k = a["metric"]
                peak = evidence_value(k, a["peak"], units)
                threshold = evidence_value(k, a["threshold"], units)
                st.write(
                    f"{label(k)} reached {pretty(k, peak, units)} at {stamp(local(a['peak_at']))}. "
                    f"The alert threshold is {a['comparison']} {pretty(k, threshold, units)}."
                )
                if k in ("aqi_value", "uv_index"):
                    st.html(
                        f"Peak {semantic_chip(k, peak)} · Threshold {semantic_chip(k, threshold)}"
                    )
                if k == "rain_probability" and flat_rain(hours):
                    st.caption(FLAT_RAIN)
                else:
                    evidence = hours.loc[local(a["first"]) : local(a["last"])]
                    if not evidence.empty:
                        trend(evidence, k, units)


def evidence_value(metric, value, units):
    if metric == "temperature_c" and units[metric] == "°F":
        return value * 1.8 + 32
    if metric == "rain_probability":
        return 100 * value
    if metric == "wind_speed_mps":
        return value * {"m/s": 1, "km/h": 3.6, "mph": 2.236936292}[units[metric]]
    return value


def bulletin(outlook, source, units):
    st.subheader("Weather bulletin")
    st.caption("Published forecast narrative and alert guidance for Islamabad.")
    if outlook.bulletin_status == "failed":
        st.warning("Bulletin publication failed for this forecast.", icon=":material/warning:")
    elif outlook.bulletin_status == "pending":
        st.caption("Bulletin verification is pending for this forecast.")
    if not outlook.report:
        st.info("A verified weather report is not yet available.")
        return

    earlier = outlook.report_issued != outlook.issued
    with st.container(border=True, key="panel_report"):
        title = "Previous verified bulletin" if earlier else "Verified bulletin"
        st.html(f'<p class="bulletin-edition">{icon("article")}{title}</p>')
        st.caption(
            f"Published for the {stamp(outlook.report_issued)} forecast · Selected display units"
        )
        if outlook.report_verified is not None:
            st.caption(f"Bulletin verified {stamp(outlook.report_verified)}")
        report = display_report(outlook.report, units)
        chips = "".join(f'<span class="chip">{escape(item)}</span> ' for item in key_stats(report))
        if chips:
            st.html(chips)
        narrative, _, alerts = report.partition("## Forecast alerts")
        st.markdown(narrative)
        if alerts:
            st.subheader("Forecast alerts")
            entries, footer_mark, footer = alerts.partition("Based on Mosamiat forecasts")
            for item in re.split(r"\n\n(?=\*\*)", entries.strip()):
                with st.container(border=True):
                    st.markdown(item)
            if footer_mark:
                st.caption(footer_mark + footer)
        st.caption(f"Source · {source}")
        with st.container(horizontal=True):
            st.html(
                '<button id="copy-bulletin" type="button">Copy bulletin</button>'
                '<span id="copy-status" role="status"></span>'
                f'<textarea hidden id="copy-body">{escape(report)}</textarea>'
                """<script>
                document.getElementById("copy-bulletin").onclick = async () => {
                    const body = document.getElementById("copy-body");
                    const status = document.getElementById("copy-status");
                    try {
                        await navigator.clipboard.writeText(body.value);
                        status.textContent = "Copied";
                    } catch {
                        body.hidden = false;
                        body.focus();
                        body.select();
                        status.textContent = "Text selected. Use your device’s copy command.";
                    }
                };
                </script>""",
                unsafe_allow_javascript=True,
                width="content",
            )
            name = f"islamabad-bulletin-{outlook.report_issued:%Y%m%d-%H%M}"
            st.download_button(
                "Download PDF",
                lambda: pdf_bytes(report),
                file_name=name + ".pdf",
                mime="application/pdf",
                on_click="ignore",
            )
            st.download_button(
                "Download text",
                report,
                file_name=name + ".txt",
                mime="text/plain",
                on_click="ignore",
            )


def provenance(outlook, source):
    with st.popover("How this forecast works", icon=":material/info:"):
        st.write(
            "Mosamiat’s models predict eight weather and air-quality variables for each of the "
            "next 24 forecast hours. The forecast uses weather inputs from Open-Meteo and "
            "air-quality inputs from Copernicus CAMS."
        )
        st.write(
            f"Verified {stamp(outlook.verified)} via {source}. "
            "The dashboard publishes a forecast after all 192 values pass readback verification."
        )
        st.caption(f"Forecast ID · {outlook.run_id}")
        st.markdown(
            "City photograph by [Imrankhakwani](https://commons.wikimedia.org/wiki/File:Faisal_Mosque_at_dusk_seen_from_Margalla_Hills.jpg), licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Resized and cropped for display."
        )
