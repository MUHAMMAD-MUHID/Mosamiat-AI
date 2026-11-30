"""Format and export the published bulletin for the forecast desk."""

import re
from html import escape
from io import BytesIO

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

from mosamiat.ui.metrics import category


def display_report(text, units):
    def convert(match):
        value = float(match[1])
        if match[2] == "°C" and units["temperature_c"] == "°F":
            return f"{value * 1.8 + 32:.1f} °F"
        if match[2] == "m/s" and units["wind_speed_mps"] != "m/s":
            unit = units["wind_speed_mps"]
            return f"{value * {'km/h': 3.6, 'mph': 2.236936292}[unit]:.1f} {unit}"
        return match[0]

    text = re.sub(r"(-?\d+(?:\.\d+)?) (°C|m/s)", convert, text)
    return re.sub(
        r"(US AQI is (\d+(?:\.\d+)?)|(\d+(?:\.\d+)?) US AQI)",
        lambda m: f"{m[0]} ({category('aqi_value', float(m[2] or m[3]))[0]})",
        text,
    )


def key_stats(report):
    stats = []
    for title, pattern in (
        ("High", r"forecast to reach (-?[\d.]+ °[CF])"),
        ("Peak AQI", r"US AQI is ([\d.]+ \([^)]+\))"),
        ("Peak UV", r"UV index peaks at (\d+(?:\.\d+)?)"),
    ):
        match = re.search(pattern, report)
        if match:
            stats.append(f"{title} · {match[1]}")
    return stats


def pdf_bytes(text):
    output = BytesIO()
    doc = SimpleDocTemplate(
        output,
        pagesize=A4,
        title="Mosamiat weather bulletin",
        leftMargin=54,
        rightMargin=54,
        topMargin=48,
        bottomMargin=48,
    )
    styles = getSampleStyleSheet()
    styles["Heading1"].textColor = colors.HexColor("#13465a")
    styles["BodyText"].leading = 16
    blocks = []
    for line in text.splitlines():
        if not line.strip():
            continue
        style = (
            "Heading1"
            if line.startswith("# ")
            else "Heading2"
            if line.startswith("## ")
            else "BodyText"
        )
        markup = re.sub(r"\*\*(.*?)\*\*", r"<b>\1</b>", escape(line.lstrip("# ")))
        blocks.extend([Paragraph(markup, styles[style]), Spacer(1, 6)])
    doc.build(blocks)
    return output.getvalue()
