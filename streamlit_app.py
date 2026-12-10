"""Streamlit entry point for the Islamabad forecast desk."""

import pandas as pd
import streamlit as st

from mosamiat.dashboard import load_outlook
from mosamiat.dashboard_ui import (
    CITY,
    alert_center,
    bulletin,
    display_units,
    explorer,
    masthead,
    overview,
    provenance,
    readiness,
)
from mosamiat.ui.styles import inject_styles

st.set_page_config(
    page_title=f"{CITY.name} weather · Mosamiat", page_icon=":material/cloud:", layout="wide"
)
inject_styles()


@st.cache_data(ttl=300, show_spinner=False)
def latest():
    return load_outlook(CITY)


# Keep widget interactions and timed refreshes in the same fragment.
@st.fragment(run_every="5m")
def forecast_desk():
    temperature, wind = masthead(latest.clear)
    try:
        with st.skeleton(height=300):
            outlook, source = latest()
    except Exception:
        st.warning("Forecast unavailable. Use Desk settings → Refresh forecast to check again.")
        return

    now = pd.Timestamp.now(tz=CITY.timezone)
    hours, units = display_units(outlook.hours, temperature, wind)
    status, expired = readiness(outlook, source, now)
    home, hourly, alerts, report = st.tabs(["Overview", "Hourly explorer", "Alerts", "Bulletin"])
    with home:
        overview(outlook, hours, units, now, status, expired)
    with hourly:
        explorer(hours, units)
    with alerts:
        alert_center(outlook, now, hours, units)
    with report:
        bulletin(outlook, source, units)
    provenance(outlook, source)


forecast_desk()
