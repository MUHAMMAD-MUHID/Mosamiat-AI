from hashlib import sha256
from zipfile import ZipFile

import httpx
import pandas as pd
import pytest
from test_collect import CITY
from test_weather_bulletin import payload

from mosamiat import dashboard
from mosamiat.agents.alerts import evaluate, forecast_hours
from mosamiat.agents.ledger import Ledger
from mosamiat.collect import CollectionError


@pytest.fixture
def app_test():
    streamlit = pytest.importorskip("streamlit")
    testing = pytest.importorskip("streamlit.testing.v1")
    streamlit.cache_data.clear()
    yield testing.AppTest
    streamlit.cache_data.clear()


def test_dashboard_server_serves_favicon():
    streamlit = pytest.importorskip("streamlit")
    testing = pytest.importorskip("starlette.testclient")
    with testing.TestClient(streamlit.App("streamlit_app.py")) as browser:
        for encoding in ("gzip", "identity"):
            response = browser.get("/favicon.png", headers={"Accept-Encoding": encoding})
            assert response.status_code == 200, encoding
            assert response.headers["content-type"] == "image/png"
            assert response.content.startswith(b"\x89PNG\r\n\x1a\n")


def issue(ledger, hour, *, completed=True):
    data = payload(f"2026-11-24T{hour}:00Z") | {"city_id": CITY.city_id}
    ledger.prepare(data)
    ledger.bulletin(CITY, data, [])
    if completed:
        ledger.log(data["run_id"], "completed", "All four agents finished")
    return data


def test_outlook_uses_latest_completed_issue_and_dates_earlier_report(tmp_path):
    ledger = Ledger(tmp_path / "ledger.sqlite3")
    first = issue(ledger, "07")
    second = issue(ledger, "08")
    issue(ledger, "09", completed=False)
    result = dashboard.read_outlook(ledger.path, CITY)
    assert result.run_id == second["run_id"]
    assert result.bulletin_status == "verified"
    assert result.report_issued == pd.Timestamp(first["issued_at_utc"])
    assert result.hours.shape == (24, 8)
    assert result.hours.index[0].hour == 14
    assert result.hours["rain_probability"].eq(10).all()


def test_outlook_uses_verified_forecast_before_bulletin_and_after_retraining_failure(tmp_path):
    ledger = Ledger(tmp_path / "ledger.sqlite3")
    first = issue(ledger, "07")
    data = payload("2026-11-24T08:00Z", aqi_value=154) | {"city_id": CITY.city_id}
    ledger.prepare(data)
    ledger.log(data["run_id"], "forecast_completed", "Remote forecast readback matched")
    failed = ledger.bulletin(CITY, data, evaluate(forecast_hours(data)))
    assert failed["report_trigger"] == "new_alert"
    ledger.log(data["run_id"], "bulletin_failed", "Terminal materialization failure")
    ledger.log(data["run_id"], "completed", "Forecast verified with a bulletin failure")
    ledger.log(data["run_id"], "retraining_failed", "RuntimeError")
    issue(ledger, "09", completed=False)
    result = dashboard.read_outlook(ledger.path, CITY)
    assert result.run_id == data["run_id"]
    assert result.bulletin_status == "failed"
    assert result.report_issued == pd.Timestamp(first["issued_at_utc"])
    assert result.hours.shape == (24, 8)


@pytest.mark.parametrize("event", [None, "bulletin_failed", "node_failed"])
def test_bulletin_tab_explains_pending_or_failed_publication(
    tmp_path, monkeypatch, app_test, event
):
    ledger = Ledger(tmp_path / "ledger.sqlite3")
    first = issue(ledger, "07")
    latest = issue(ledger, "08", completed=False)
    ledger.log(latest["run_id"], "forecast_completed", "192 remote forecast rows matched")
    if event:
        ledger.log(latest["run_id"], event, "weather_report: materialization failed")
    result = dashboard.read_outlook(ledger.path, CITY)
    assert result.run_id == latest["run_id"]
    assert result.hours.shape == (24, 8)
    assert result.report_issued == pd.Timestamp(first["issued_at_utc"])
    monkeypatch.setattr(dashboard, "load_outlook", lambda city: (result, "Local verified ledger"))
    app = app_test.from_file("streamlit_app.py", default_timeout=15).run()
    assert not app.exception
    if event:
        assert result.bulletin_status == "failed"
        assert any("Bulletin publication failed" in warning.value for warning in app.warning)
    else:
        assert result.bulletin_status == "pending"
        assert any("Bulletin verification is pending" in item.value for item in app.caption)
    assert any("Published for the" in item.value for item in app.caption)


def test_cloud_download_checksum_and_offline_fallback(tmp_path, monkeypatch):
    ledger = Ledger(tmp_path / "ledger.sqlite3")
    data = issue(ledger, "08")
    bundle = tmp_path / "fixture.zip"
    with ZipFile(bundle, "w") as zipped:
        zipped.write(ledger.path, "ledger.sqlite3")
    content = bundle.read_bytes()
    name = f"ledger-0000000001-{sha256(content).hexdigest()}.zip"
    cache = tmp_path / "cache" / CITY.city_id
    cache.mkdir(parents=True)

    def reply(request):
        assert request.method == "GET"
        if "getProjectInfo" in request.url.path:
            return httpx.Response(200, json={"projectId": 42})
        if request.url.params.get("action") == "listing":
            return httpx.Response(200, json={"items": [{"attributes": {"name": name}}]})
        return httpx.Response(200, content=content)

    with httpx.Client(
        base_url="https://example.test/", transport=httpx.MockTransport(reply)
    ) as client:
        result = dashboard._fetch_checkpoint(client, "city", CITY, cache)
    assert result.run_id == data["run_id"]

    def offline(*args):
        raise ConnectionError

    monkeypatch.setattr(dashboard, "_cloud_outlook", offline)
    result, source = dashboard.load_outlook(CITY, cache.parent, tmp_path / "absent")
    assert source == "Cached Hopsworks checkpoint" and result.run_id == data["run_id"]
    (cache / name).write_bytes(b"damaged")
    with pytest.raises(CollectionError, match="No verified forecast"):
        dashboard.load_outlook(CITY, cache.parent, tmp_path / "absent")


def test_desk_unit_switching_window_and_hour_comparison(tmp_path, monkeypatch, app_test):
    ledger = Ledger(tmp_path / "ledger.sqlite3")
    issue(ledger, "07")
    outlook = dashboard.read_outlook(ledger.path, CITY)
    outlook.alerts = evaluate(forecast_hours(payload("2025-01-01T05:00Z", aqi_value=152)))
    outlook.hours.iloc[12, outlook.hours.columns.get_loc("temperature_c")] = 30
    monkeypatch.setattr(dashboard, "load_outlook", lambda city: (outlook, "Local verified ledger"))
    app = app_test.from_file("streamlit_app.py", default_timeout=15).run()
    assert not app.exception
    assert [tab.label for tab in app.tabs] == ["Overview", "Hourly explorer", "Alerts", "Bulletin"]
    app.radio[0].set_value("°F")
    app.radio[1].set_value("km/h")
    app.get("button_group")[0].set_value(6)
    app.run()
    assert not app.exception
    table = app.dataframe[0].value
    compare = [item.proto.body for item in app.get("html") if 'class="compare"' in item.proto.body]
    assert len(table) == 6 and table["Temperature (°F)"].eq(68).all()
    assert table["Wind speed (km/h)"].eq(10.8).all()
    assert table["Rain chance (%)"].eq(10).all()
    assert len(compare) == 2 and "68.0 °F" in compare[0] and "86.0 °F" in compare[1]
    assert "▲ 18.0 °F" in compare[1]
    assert compare[0].count("<dt>") == 8 and outlook.hours.temperature_c.iloc[0] == 20

    selectors = {box.label: box for box in app.get("button_group")}
    selectors["Alert status"].set_value("Ended")
    selectors["Severity"].set_value("Elevated")
    selectors["Guidance for"].set_value("Outdoor workers")
    app.run()
    assert not app.exception
    assert any(item.value == outlook.alerts[0]["workers"] for item in app.markdown)
    next(box for box in app.get("button_group") if box.label == "Severity").set_value(
        "Advisory"
    ).run()
    assert any(item.value == "No alerts match these filters." for item in app.info)


def test_hourly_explorer_survives_refresh_and_input_in_the_same_rerun(
    tmp_path, monkeypatch, app_test
):
    from streamlit.proto.WidgetStates_pb2 import WidgetStates
    from streamlit.runtime.scriptrunner import RerunData, ScriptRunnerEvent
    from streamlit.testing.v1.local_script_runner import LocalScriptRunner

    ledger = Ledger(tmp_path / "ledger.sqlite3")
    issue(ledger, "07")
    outlook = dashboard.read_outlook(ledger.path, CITY)
    monkeypatch.setattr(dashboard, "load_outlook", lambda city: (outlook, "Local verified ledger"))

    start = LocalScriptRunner.start

    def start_with_queued_refresh(runner):
        def queue_refresh(sender, *, event, **_):
            if event != ScriptRunnerEvent.SCRIPT_STOPPED_WITH_SUCCESS:
                return
            messages = sender.forward_msgs()
            timer = next(
                msg.auto_rerun.fragment_id for msg in messages if msg.HasField("auto_rerun")
            )
            control = next(
                msg.delta
                for msg in messages
                if msg.delta.new_element.button_group.label == "Forecast window"
            )
            widgets = WidgetStates()
            selection = widgets.widgets.add(id=control.new_element.button_group.id)
            selection.string_array_value.data.append("6 h")
            # A timer and a widget interaction can be queued before the runner resumes.
            sender.request_rerun(RerunData(fragment_id=timer, is_auto_rerun=True))
            sender.request_rerun(RerunData(fragment_id=control.fragment_id, widget_states=widgets))

        runner.on_event.connect(queue_refresh, weak=False)
        start(runner)

    monkeypatch.setattr(LocalScriptRunner, "start", start_with_queued_refresh)
    app = app_test.from_file("streamlit_app.py", default_timeout=15).run()

    assert not app.exception
    assert len(app.dataframe[0].value) == 6
    assert any(item.value == "Compare two hours" for item in app.subheader)


def test_dashboard_labels_previous_bulletin_with_its_own_verification(
    tmp_path, monkeypatch, app_test
):
    ledger = Ledger(tmp_path / "ledger.sqlite3")
    first = issue(ledger, "07")
    ledger.log(first["run_id"], "bulletin_verified", "daily")
    verification = Ledger.history(ledger.path, first["run_id"])[-1]["at_utc"]
    latest = issue(ledger, "08", completed=False)
    ledger.log(latest["run_id"], "forecast_completed", "Readback matched all 192 rows")
    ledger.log(latest["run_id"], "bulletin_failed", "Terminal failure")
    result = dashboard.read_outlook(ledger.path, CITY)
    assert result.report_verified == pd.Timestamp(verification)
    monkeypatch.setattr(dashboard, "load_outlook", lambda city: (result, "Local verified ledger"))

    app = app_test.from_file("streamlit_app.py", default_timeout=15).run()

    assert not app.exception
    assert any("Previous verified bulletin" in item.proto.body for item in app.get("html"))
    assert any("Bulletin verified" in item.value for item in app.caption)


def test_hourly_chart_preserves_pakistan_time_and_unrounded_values(monkeypatch):
    pytest.importorskip("streamlit")
    from mosamiat import dashboard_chart

    values = [14.012345, 14.678901]
    clock = pd.date_range("2026-11-24 23:00", periods=2, freq="h", tz=CITY.timezone)
    hours = pd.DataFrame({"temperature_c": values}, index=clock)

    def capture(rows, spec, **kwargs):
        assert rows["Hour"].tolist() == ["24 Nov 23:00", "25 Nov 00:00"]
        assert rows["Value"].tolist() == values
        assert spec["encoding"]["x"]["sort"] == rows["Hour"].tolist()
        assert spec["encoding"]["y"]["title"] == "Temperature (°C)"
        assert spec["layer"][0]["mark"]["type"] == "area"
        assert spec["layer"][3]["encoding"]["tooltip"][1]["field"] == "Value"

    monkeypatch.setattr(dashboard_chart.st, "vega_lite_chart", capture)
    dashboard_chart.trend(hours, "temperature_c", {"temperature_c": "°C"})
