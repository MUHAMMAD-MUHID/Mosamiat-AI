"""Hourly forecast chart and table presentation."""

import pandas as pd
import streamlit as st

from mosamiat.dashboard import FIELDS
from mosamiat.ui.metrics import AQI, category


def label(metric):
    return FIELDS[metric][0]


def series_chart(hours, metric, units, secondary=False):
    clock = hours.index.strftime("%d %b %H:%M").tolist()
    values = hours[metric]
    rows = pd.DataFrame({"Hour": clock, "Value": values.to_numpy()})
    title = f"{label(metric)} ({units[metric]})"
    color = "#ad77df" if secondary else "#15889c"
    rows["Night"] = (hours.index.hour < 6) | (hours.index.hour >= 18)
    bearing = metric == "wind_direction_deg"
    ticks = clock[:: max(1, (len(clock) + 3) // 4)]
    x = {
        "field": "Hour",
        "type": "ordinal",
        "sort": clock,
        "axis": {
            "title": "Forecast hour (PKT)",
            "values": ticks,
            "labelExpr": "slice(datum.label, -5)",
            "labelAngle": 0,
            "labelPadding": 10,
            "titlePadding": 12,
        },
    }
    y = {
        "field": "Value",
        "type": "quantitative",
        "title": title,
        "scale": {"domain": [0, 360]} if bearing else {"zero": False},
        "axis": {
            "orient": "right" if secondary else "left",
            "tickCount": 5,
            "titlePadding": 12,
            "labelPadding": 6,
        },
    }
    tip = [
        {"field": "Hour", "type": "nominal", "title": "Forecast hour (PKT)"},
        {"field": "Value", "type": "quantitative", "title": title, "format": ".12~g"},
    ]
    if metric in ("aqi_value", "uv_index"):
        rows["Category"] = [category(metric, v)[0] for v in values]
        tip.append({"field": "Category", "type": "nominal"})
    layers = []
    if not bearing:
        layers.extend(
            [
                {
                    "mark": {
                        "type": "area",
                        "clip": True,
                        "color": {
                            "gradient": "linear",
                            "x1": 0,
                            "x2": 0,
                            "y1": 0,
                            "y2": 1,
                            "stops": [
                                {"offset": 0, "color": color},
                                {"offset": 1, "color": "transparent"},
                            ],
                        },
                        "opacity": 0.32,
                        "interpolate": "monotone",
                    },
                    "encoding": {"y2": {"datum": float(values.min())}},
                },
                {
                    "mark": {
                        "type": "line",
                        "strokeWidth": 2.5,
                        "color": color,
                        "interpolate": "monotone",
                        "strokeDash": [6, 3] if secondary else [1, 0],
                    }
                },
            ]
        )
    layers.extend(
        [
            {"mark": {"type": "point", "filled": True, "color": color, "size": 32, "opacity": 1}},
            {
                "params": [
                    {
                        "name": "hover_" + metric,
                        "select": {
                            "type": "point",
                            "fields": ["Hour"],
                            "on": "pointerover",
                            "clear": "pointerout",
                        },
                    }
                ],
                "mark": {"type": "rect", "opacity": 0},
                "encoding": {"y": {"value": 0}, "y2": {"value": "height"}, "tooltip": tip},
            },
            {
                "mark": {"type": "rule", "strokeDash": [4, 4]},
                "encoding": {
                    "y": {"value": 0},
                    "y2": {"value": "height"},
                    "opacity": {
                        "condition": {"param": "hover_" + metric, "empty": False, "value": 0.7},
                        "value": 0,
                    },
                },
            },
        ]
    )
    if not secondary:
        layers.append(
            {
                "transform": [{"filter": "datum.Night"}],
                "mark": {"type": "rect", "color": "#797ac4", "opacity": 0.09},
                "encoding": {"y": {"value": 0}, "y2": {"value": "height"}, "tooltip": tip},
            }
        )
        for i, (kind, index) in enumerate([("High", values.idxmax()), ("Low", values.idxmin())]):
            if i and values.min() == values.max():
                break
            clock_label = index.strftime("%d %b %H:%M")
            layers.append(
                {
                    "transform": [{"filter": {"field": "Hour", "equal": clock_label}}],
                    "mark": {
                        "type": "text",
                        "align": "right" if index == hours.index[-1] else "left",
                        "dy": -12 if i == 0 else 12,
                        "fontWeight": "bold",
                    },
                    "encoding": {"text": {"value": kind}, "tooltip": tip},
                }
            )
    if metric == "aqi_value":
        lower = max(0, float(values.min()) - 3)
        upper = float(values.max()) + 3
        for limit, _, band in AQI:
            top = min(limit + 0.5, upper)
            if top > lower:
                layers.insert(
                    0,
                    {
                        "data": {"values": [{}]},
                        "mark": {"type": "rect", "color": band, "opacity": 0.12},
                        "encoding": {
                            "x": {"value": 0},
                            "x2": {"value": "width"},
                            "y": {"datum": lower, "type": "quantitative"},
                            "y2": {"datum": top},
                        },
                    },
                )
            lower = max(lower, limit + 0.5)
            if lower >= upper:
                break
    return rows, {"encoding": {"x": x, "y": y}, "layer": layers}


def trend(hours, metric, units, overlay=None):
    rows, chart = series_chart(hours, metric, units)
    if overlay:
        extra, second = series_chart(hours, overlay, units, secondary=True)
        rows["Other"] = extra["Value"]
        extra["Other"] = rows["Value"]
        for spec, other in ((chart, overlay), (second, metric)):
            for layer in spec["layer"]:
                tooltip = layer.get("encoding", {}).get("tooltip")
                if tooltip and all(item["field"] != "Other" for item in tooltip):
                    tooltip.append(
                        {
                            "field": "Other",
                            "type": "quantitative",
                            "title": f"{label(other)} ({units[other]})",
                            "format": ".2~f",
                        }
                    )
                    if other in ("aqi_value", "uv_index"):
                        tooltip.append(
                            {
                                "field": "OtherCategory",
                                "type": "nominal",
                                "title": label(other) + " category",
                            }
                        )
        rows["OtherCategory"] = extra.get("Category", "")
        extra["OtherCategory"] = rows.get("Category", "")
        rows = pd.concat(
            [rows.assign(Series=metric), extra.assign(Series=overlay)], ignore_index=True
        )
        chart = {
            "layer": [
                dict(chart, transform=[{"filter": {"field": "Series", "equal": metric}}]),
                dict(second, transform=[{"filter": {"field": "Series", "equal": overlay}}]),
            ],
            "resolve": {"scale": {"y": "independent"}},
        }
    chart.update(
        height=245,
        background="transparent",
        config={
            "view": {"stroke": None},
            "axis": {"domain": False, "ticks": False, "labelFontSize": 11, "titleLimit": 145},
        },
    )
    st.vega_lite_chart(rows, chart, width="stretch")
