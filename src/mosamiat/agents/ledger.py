"""Checkpoint the first forecast for a city/hour and verify its remote ledger rows."""

import json
import sqlite3
import time
from contextlib import closing
from pathlib import Path

import pandas as pd

from mosamiat.agents.alerts import RULE_VERSION, forecast_hours, new_episodes
from mosamiat.agents.weather_report import add_groq_summary, render
from mosamiat.collect import CollectionError
from mosamiat.hopsworks_compat import kafka_write_options

HOURLY_GROUPS = {
    "mosamiat_agent_audit",
    "mosamiat_hourly_features",
    "mosamiat_forecast_ledger",
    "mosamiat_weather_bulletins",
    "mosamiat_drift_log",
}
STALE_EXECUTION_AGE = pd.Timedelta(minutes=30)


class Ledger:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        with closing(sqlite3.connect(path)) as db, db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS runs (run_id TEXT PRIMARY KEY, payload TEXT NOT NULL)"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS events (run_id TEXT, at_utc TEXT, status TEXT, detail TEXT)"
            )
            db.execute("""CREATE TABLE IF NOT EXISTS bulletins (
                run_id TEXT PRIMARY KEY, city_id TEXT, issued_at_utc TEXT, local_day TEXT,
                has_report INTEGER, content TEXT NOT NULL)""")

    def get(self, run_id):
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute("SELECT payload FROM runs WHERE run_id=?", (run_id,)).fetchone()
        return json.loads(row[0]) if row else None

    def prepare(self, payload):
        run_id = payload["run_id"]
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute(
                "INSERT OR IGNORE INTO runs VALUES (?, ?)",
                (run_id, json.dumps(payload, allow_nan=False)),
            )
        return self.get(run_id)

    def log(self, run_id, status, detail):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute(
                "INSERT INTO events VALUES (?, ?, ?, ?)",
                (run_id, pd.Timestamp.now(tz="UTC").isoformat(), status, detail),
            )

    @staticmethod
    def history(path: Path, run_id: str):
        if not path.is_file():
            return []
        with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as db:
            db.row_factory = sqlite3.Row
            return [
                dict(row)
                for row in db.execute(
                    "SELECT at_utc, status, detail FROM events WHERE run_id=? ORDER BY rowid",
                    (run_id,),
                )
            ]

    def bulletin(self, city, payload, alerts):
        run_id = payload["run_id"]
        issued = pd.Timestamp(payload["issued_at_utc"])
        day = issued.tz_convert(city.timezone).date().isoformat()
        with closing(sqlite3.connect(self.path, timeout=30)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT content FROM bulletins WHERE run_id=?", (run_id,)).fetchone()
            if row:
                return json.loads(row[0])
            # A failed publication must not suppress the next daily report or alert update.
            published_or_pending = """COALESCE((
                SELECT status FROM events WHERE events.run_id = bulletins.run_id
                AND status IN ('bulletin_verified', 'bulletin_publish_failed')
                ORDER BY rowid DESC LIMIT 1
            ), '') != 'bulletin_publish_failed'"""
            previous = db.execute(
                f"SELECT content FROM bulletins WHERE city_id=? AND issued_at_utc<? "
                f"AND {published_or_pending} ORDER BY issued_at_utc DESC LIMIT 1",
                (city.city_id, issued.isoformat()),
            ).fetchone()
            daily = not db.execute(
                f"SELECT 1 FROM bulletins WHERE city_id=? AND local_day=? AND has_report=1 "
                f"AND {published_or_pending} LIMIT 1",
                (city.city_id, day),
            ).fetchone()
            new = new_episodes(alerts, json.loads(previous[0])["alerts"] if previous else [])
            reasons = [
                label
                for label, triggered in (("daily", daily), ("new_alert", bool(new)))
                if triggered
            ]
            report = render(city, payload, forecast_hours(payload), alerts) if reasons else ""
            if report:
                report, audit = add_groq_summary(report)
                if audit is not None:
                    db.execute(
                        "INSERT INTO events VALUES (?, ?, ?, ?)",
                        (
                            run_id,
                            pd.Timestamp.now(tz="UTC").isoformat(),
                            "groq_call",
                            json.dumps(audit, ensure_ascii=False),
                        ),
                    )
            result = dict(
                run_id=run_id,
                city_id=city.city_id,
                issued_at_utc=issued.isoformat(),
                rule_version=RULE_VERSION,
                alerts=alerts,
                new_alert_count=len(new),
                report_trigger="+".join(reasons) or "skipped",
                report=report,
            )
            db.execute(
                "INSERT INTO bulletins VALUES (?,?,?,?,?,?)",
                (
                    run_id,
                    city.city_id,
                    issued.isoformat(),
                    day,
                    int(bool(report)),
                    json.dumps(result, allow_nan=False),
                ),
            )
            return result


def publish(store, payload, *, reconcile=False):
    forecast_hours(payload)
    metadata = {
        k: v
        for k, v in payload.items()
        if k not in {"forecasts", "snapshot_path", "input_features"}
    }
    frame = pd.DataFrame(payload["forecasts"]).assign(**metadata)
    frame["forecast_id"] = frame.run_id + "_" + frame.horizon_hours.astype(str) + "_" + frame.metric
    timestamps = ["target_at_utc", "reference_at_utc", "issued_at_utc", "retrieved_at_utc"]
    for column in timestamps:
        frame[column] = pd.to_datetime(frame[column], utc=True)
    _write_verified(
        store,
        frame,
        "mosamiat_forecast_ledger",
        "forecast_id",
        "target_at_utc",
        timestamps,
        "Hourly Islamabad model forecasts with source and model versions.",
        reconcile=reconcile,
    )


def publish_bulletin(store, result, *, reconcile=False):
    record = dict(result, alerts=json.dumps(result["alerts"], ensure_ascii=False, allow_nan=False))
    frame = pd.DataFrame([record])
    frame["issued_at_utc"] = pd.to_datetime(frame.issued_at_utc, utc=True)
    _write_verified(
        store,
        frame,
        "mosamiat_weather_bulletins",
        "run_id",
        "issued_at_utc",
        ["issued_at_utc"],
        "Forecast alerts and weather report decisions per hourly run.",
        reconcile=reconcile,
    )


def publish_groq_call(store, run_id, event, *, reconcile=False):
    audit = json.loads(event["detail"])
    audit["prompt"] = json.dumps(audit["prompt"], ensure_ascii=False)
    frame = pd.DataFrame([dict(audit, run_id=run_id, called_at_utc=event["at_utc"])])
    frame["called_at_utc"] = pd.to_datetime(frame.called_at_utc, utc=True)
    _write_verified(
        store,
        frame,
        "mosamiat_groq_calls",
        "run_id",
        "called_at_utc",
        ["called_at_utc"],
        "Groq weather report prompts, responses, latency and outcomes.",
        reconcile=reconcile,
    )


class MaterializationError(CollectionError):
    """A Hopsworks offline write failed or did not reach a terminal state."""

    def __init__(self, message, *, terminal_failure=False):
        super().__init__(message)
        self.terminal_failure = terminal_failure


def _materialization_api(name, action, call, *args, **kwargs):
    try:
        return call(*args, **kwargs)
    except Exception as error:
        from hopsworks_common.client.exceptions import RestAPIError

        if not isinstance(error, RestAPIError):
            raise
        status = error.response.status_code
        raise MaterializationError(f"{name} {action} failed (HTTP {status})") from error


def _wait_for_materialization(
    job, name, timeout=360, *, execution_id=None, after_id=None, accept_failure=False
):
    deadline = time.monotonic() + timeout
    state = "unknown"
    while True:
        # The SDK returns executions newest first. Follow the same ID on later polls.
        executions = _materialization_api(name, "execution lookup", job.get_executions)
        if executions and execution_id is None and executions[0].id != after_id:
            execution_id = executions[0].id
        current = next((item for item in executions if item.id == execution_id), None)
        if current is not None:
            state = getattr(current, "state", "unknown")
            if current.success is True or (accept_failure and current.success is False):
                return execution_id
            if current.success is False:
                raise MaterializationError(
                    f"{name} materialization {execution_id} failed ({state})",
                    terminal_failure=state not in {"KILLED", "STOPPED"},
                )
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            execution = execution_id if execution_id is not None else f"after {after_id}"
            raise MaterializationError(
                f"{name} materialization {execution} exceeded {timeout}s (state: {state})"
            )
        time.sleep(min(5, remaining))


def _clear_hourly_execution(group, name):
    job = group.materialization_job
    executions = _materialization_api(name, "execution lookup", job.get_executions)
    if not executions:
        return None
    latest = executions[0]
    if latest.success is not None:
        return latest.id
    submitted = pd.to_datetime(latest.submission_time, utc=True, errors="coerce")
    timeout = 360
    if pd.Timestamp.now(tz="UTC") - submitted >= STALE_EXECUTION_AGE:
        print(
            f"::warning::{name}: stopping stale materialization {latest.id} ({latest.state})",
            flush=True,
        )
        _materialization_api(name, f"stop of execution {latest.id}", latest.stop)
        timeout = 90
    # The backend must confirm the execution is terminal before new rows are sent.
    return _wait_for_materialization(
        job, name, timeout, execution_id=latest.id, accept_failure=True
    )


def _write_verified(
    store,
    frame,
    name,
    key,
    event_time,
    timestamps,
    description,
    *,
    reconcile=False,
    version=1,
    revisions=False,
):
    group = store.get_or_create_feature_group(
        name=name,
        version=version,
        primary_key=[key],
        event_time=event_time,
        online_enabled=False,
        time_travel_format="HUDI",
        statistics_config=False,
        description=description,
    )
    if list(group.primary_key) != [key] or group.event_time != event_time:
        raise CollectionError(f"Incompatible {name} keys")

    def read(keys=None):
        print(f"Reading back {name}", flush=True)
        predicate = group.run_id == frame.run_id.iloc[0] if keys is None else group[key].isin(keys)
        actual = (
            group.select_all()
            .filter(predicate)
            .read(read_options={"arrow_flight_config": {"timeout": 90}})
        )
        if revisions and not actual.empty:
            # Multiple revisions can coexist. Only this snapshot's exact keys are eligible.
            actual = actual.loc[actual[key].isin(frame[key] if keys is None else keys)].copy()
        if not actual.empty:
            for column in timestamps:
                actual[column] = pd.to_datetime(actual[column], utc=True)
        return actual

    def verify(expected, actual):
        if len(actual) != len(expected) or set(actual.columns) != set(expected.columns):
            raise CollectionError(f"{name} readback differs from the saved run")
        try:
            pd.testing.assert_frame_equal(
                expected.set_index(key).sort_index().sort_index(axis=1),
                actual.set_index(key).sort_index().sort_index(axis=1),
                check_dtype=False,
                rtol=1e-9,
                atol=1e-9,
            )
        except AssertionError as error:
            raise CollectionError(f"{name} readback differs from the saved run") from error

    previous_execution = None
    if name in HOURLY_GROUPS and group.id is not None:
        previous_execution = _clear_hourly_execution(group, name)

    pending = frame
    prior = None
    if revisions and (frame[key].duplicated().any() or frame.run_id.nunique() != 1):
        raise CollectionError("Expected unique revision keys for one city")
    if reconcile and (not revisions or group.id is not None):
        actual = read()
        if not actual.empty:
            matching = frame.loc[frame[key].isin(actual[key])]
            verify(matching, actual)
            prior = actual
            pending = frame.loc[~frame[key].isin(actual[key])]
            if pending.empty:
                print(f"{name}: verified existing {len(actual)} rows", flush=True)
                return actual
    print(f"Publishing {len(pending)} rows to {name}", flush=True)
    started = time.perf_counter()
    job, _ = _materialization_api(
        name,
        "insert or materialization start",
        group.insert,
        pending,
        operation="upsert",
        write_options=kafka_write_options(group),
        wait=False,
    )
    if job is not None:
        try:
            _wait_for_materialization(job, name, after_id=previous_execution)
        except MaterializationError as error:
            if not error.terminal_failure:
                # A timeout may leave a live writer. Never start an overlapping job.
                raise
            print(f"{name}: retrying failed materialization once", flush=True)
            # Records are already in Kafka. Rerun without inserting them again.
            execution = _materialization_api(
                name, "materialization retry start", job.run, await_termination=False
            )
            if execution is None:
                raise MaterializationError(
                    f"{name} retry was blocked by an active execution"
                ) from error
            _wait_for_materialization(job, name, execution_id=execution.id)
    if revisions and prior is not None and len(pending) <= 128:
        # Verified immutable rows need no second full read after a small append.
        actual = pd.concat([prior, read(pending[key].tolist())], ignore_index=True)
    else:
        actual = read()
    verify(frame, actual)
    print(
        f"Verified {name} rows={len(pending)} elapsed_s={time.perf_counter() - started:.1f}",
        flush=True,
    )
    return actual


def publish_audit(store, bulletin, drift, events, *, reconcile=False):
    """One verified record per issue, with complete agent payloads including failed calls."""
    calls = [
        {"called_at_utc": e["at_utc"], **json.loads(e["detail"])}
        for e in events
        if e["status"] == "groq_call"
    ]

    def encode(value):
        return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True)

    frame = pd.DataFrame(
        [
            dict(
                run_id=bulletin["run_id"],
                city_id=bulletin["city_id"],
                issued_at_utc=pd.Timestamp(bulletin["issued_at_utc"]),
                report_trigger=bulletin["report_trigger"],
                bulletin_json=encode(bulletin),
                call_count=len(calls),
                calls_json=encode(calls),
                drift_status=drift.get("monitoring_status", "assessed"),
                drift_json=encode(drift),
            )
        ]
    )
    _write_verified(
        store,
        frame,
        "mosamiat_agent_audit",
        "run_id",
        "issued_at_utc",
        ["issued_at_utc"],
        "Hourly bulletin, all LLM calls and drift decisions.",
        reconcile=reconcile,
    )
