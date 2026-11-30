# Mosamiat weather dashboard

## What changed and why

We gave the desk a dark and light theme, clearer charts, and an alert timeline so you can see what matters at a glance. You can compare hours, find a better time to go outside, and save the bulletin. Older forecasts now show when they ended, so you know how fresh the numbers are.

## Free hosting

On Streamlit Community Cloud, use `streamlit_app.py` as the entry point and choose Python 3.11. The default uv environment includes the dashboard. Add `HOPSWORKS_HOST`, `HOPSWORKS_PROJECT`, and a read-only `HOPSWORKS_API_KEY` as top-level app secrets so the hosted desk can read published forecasts.

Mosamiat displays 24 hours of weather and air-quality predictions for Islamabad. Run it from the project root with the existing `HOPSWORKS_HOST`, `HOPSWORKS_PROJECT` and `HOPSWORKS_API_KEY` environment settings or local `.env` file.

```powershell
& ./.tools/bootstrap/bin/uv.exe sync --locked --inexact --extra dashboard
& ./.venv/Scripts/python.exe -m streamlit run streamlit_app.py --server.address 127.0.0.1
```

Open the local URL printed in the terminal. The desk checks for a new verified forecast every five minutes. Use **Desk settings** to refresh manually or switch temperature and wind-speed units. Use the top-right menu to choose **Light**, **Dark** or **System**. Streamlit remembers the theme in the browser. Unit choices stay with the current session.

## Using the desk

- **Overview** shows the selected forecast hour over a photograph of Islamabad, with metric trends, changes from the previous hour, AQI and UV categories, and wind bearing. The comfort estimate uses temperature, humidity and wind. Outdoor windows compare pairs of forecast hours by air quality, UV and temperature. Expired forecasts show the last published hour and historical windows.
- **Hourly explorer** supports 6-, 12- and 24-hour windows. Select metrics to plot in pairs, and drag the range slider to zoom. Night shading represents 18:00–06:00 PKT. Flat rain probability appears as a climatology estimate. The table and CSV retain the selected window while zooming. Compare any two hours using the comparison cards.
- **Alerts** displays forecast threshold crossings on a 24-hour timeline. Filter by state and severity, choose an audience, and open the evidence panel for the threshold, peak and hourly readings.
- **Bulletin** shows key statistics and the verified narrative in the selected units. Copy the report or download it as PDF or text. Earlier reports retain their own timestamps and statistics.
- **How this forecast works** shows the inputs, forecast verification timestamp, and forecast ID.

## Forecast freshness and verification

All displayed times use Pakistan Standard Time (UTC+5). The issue time records when the forecast was made. The verification time records when the forecast readback succeeded. The desk marks overdue updates and forecasts whose full 24-hour window has ended. After expiry, the overview displays the last forecast hour and labels it accordingly.

The dashboard reads the latest checksum-addressed ledger in Hopsworks and selects the latest verified forecast by issue time. It requires all 192 values across eight metrics and 24 hours, checks coverage and units, and converts stored rain probability from a fraction to a percentage for display. Pending or failed bulletins use alerts computed from the verified forecast. Drift and retraining have separate ledger statuses.

The desk identifies the source above the tabs. When Hopsworks is unavailable, it attempts a cached verified checkpoint under `data/dashboard/` and then the local verified forecast ledger. If no verified forecast can be loaded, it shows an unavailable state with access to manual refresh.

## Implementation

`streamlit_app.py` owns the refresh lifecycle. `src/mosamiat/dashboard_ui.py` renders the desk and `src/mosamiat/dashboard_chart.py` defines the Vega-Lite chart. The Streamlit configuration supplies theme colors to native controls, charts, and tables. `src/mosamiat/ui/styles.py` styles the hero and responsive metrics, including the browser’s reduced-motion preference.

The Islamabad photograph is illustrative. The resized WebP uses the original license. [Photograph by Imrankhakwani on Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Faisal_Mosque_at_dusk_seen_from_Margalla_Hills.jpg). [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
