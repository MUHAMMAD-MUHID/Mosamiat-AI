import json
import shutil
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest
from test_collect import CITY

scheduled = pytest.importorskip("mosamiat.scheduled")


def test_materialization_polls_original_job_and_bounds_wait(monkeypatch):
    from mosamiat.agents import ledger

    monkeypatch.setattr(ledger.time, "sleep", lambda _: None)
    running = SimpleNamespace(id=12, success=None)
    finished = SimpleNamespace(id=12, success=True)
    unrelated = SimpleNamespace(id=13, success=False)
    job = Mock()
    job.get_executions.side_effect = [[running], [unrelated, finished]]
    ledger._wait_for_materialization(job, "features")
    job.get_executions.side_effect = [[running]]
    with pytest.raises(scheduled.CollectionError, match="exceeded"):
        ledger._wait_for_materialization(job, "features", timeout=0)
    job.get_executions.side_effect = [[unrelated]]
    with pytest.raises(scheduled.CollectionError, match="failed"):
        ledger._wait_for_materialization(job, "features")
    job.get_executions.side_effect = [[unrelated, finished]]
    ledger._wait_for_materialization(job, "features", execution_id=12)
    job.get_executions.side_effect = [[SimpleNamespace(id=14, success=False, state="KILLED")]]
    with pytest.raises(ledger.MaterializationError) as stopped:
        ledger._wait_for_materialization(job, "features")
    assert not stopped.value.terminal_failure


@pytest.mark.parametrize("outcome", ["cleared", "still_running", "recent"])
def test_hourly_writer_clears_stale_execution_before_inserting(monkeypatch, outcome):
    from mosamiat.agents import ledger

    name = "mosamiat_hourly_features"
    now = pd.Timestamp("2026-12-11T08:00:00Z")
    timestamp = Mock(wraps=pd.Timestamp, now=Mock(return_value=now))
    monkeypatch.setattr(ledger.pd, "Timestamp", timestamp)
    monkeypatch.setattr(ledger.time, "monotonic", Mock(side_effect=[0, 360, 360, 365]))
    monkeypatch.setattr(ledger.time, "sleep", Mock())
    job = Mock()
    age = 5 if outcome == "recent" else 60
    active = Mock(
        id=320612,
        success=None,
        state="INITIALIZING",
        submission_time=(now - pd.Timedelta(minutes=age)).isoformat(),
    )
    stopped = SimpleNamespace(id=320612, state="KILLED", success=False)
    finished = SimpleNamespace(id=320613, state="FINISHED", success=True)
    frame = pd.DataFrame({"run_id": ["saved"], "value": [1.5]})
    group = Mock(id=1, materialization_job=job, primary_key=["run_id"], event_time="at")
    store = Mock()
    store.get_or_create_feature_group.return_value = group
    group.select_all.return_value.filter.return_value.read.return_value = frame.copy()
    calls = Mock()
    calls.attach_mock(active.stop, "stop")
    calls.attach_mock(job.get_executions, "executions")
    calls.attach_mock(group.insert, "insert")
    group.insert.return_value = (job, None)
    args = (store, frame, name, "run_id", "at", [], "test hourly features")

    if outcome == "cleared":
        # Even if the just-stopped execution is still first after insert, only the new ID counts.
        job.get_executions.side_effect = [[active], [stopped], [stopped], [finished, stopped]]
        pd.testing.assert_frame_equal(ledger._write_verified(*args), frame)
        assert [call[0] for call in calls.mock_calls] == [
            "executions",
            "stop",
            "executions",
            "insert",
            "executions",
            "executions",
        ]
    else:
        job.get_executions.return_value = [active]
        with pytest.raises(ledger.MaterializationError, match="320612.*INITIALIZING"):
            ledger._write_verified(*args)
        group.insert.assert_not_called()
        assert active.stop.call_count == (0 if outcome == "recent" else 1)


@pytest.mark.parametrize("outcome", ["success", "failed", "timeout", "blocked", "api_error"])
def test_materialization_recovery_does_not_resend_records_or_overlap_jobs(monkeypatch, outcome):
    from mosamiat.agents import ledger

    frame = pd.DataFrame({"run_id": ["saved"], "value": [1.5]})
    group = Mock(primary_key=["run_id"], event_time="at")
    store = Mock()
    store.get_or_create_feature_group.return_value = group
    group.select_all.return_value.filter.return_value.read.return_value = frame.copy()
    job = Mock()
    group.insert.return_value = (job, None)
    job.run.return_value = SimpleNamespace(id=42)
    if outcome == "blocked":
        job.run.return_value = None
    if outcome == "api_error":
        from hopsworks_common.client.exceptions import RestAPIError
        from requests import Response

        response = Response()
        response.status_code = 503
        response._content = b'{"errorMsg": "private backend details"}'
        job.run.side_effect = RestAPIError("https://private.example", response)
    error = ledger.MaterializationError("first attempt", terminal_failure=outcome != "timeout")
    poll = Mock(side_effect=[error, None if outcome == "success" else error])
    monkeypatch.setattr(ledger, "_wait_for_materialization", poll)

    args = (store, frame, "features", "run_id", "at", [], "test features")
    if outcome == "success":
        pd.testing.assert_frame_equal(ledger._write_verified(*args), frame)
    else:
        match = {
            "blocked": "retry was blocked",
            "api_error": "^features materialization retry start failed \\(HTTP 503\\)$",
        }.get(outcome)
        with pytest.raises(ledger.MaterializationError, match=match):
            ledger._write_verified(*args)
    group.insert.assert_called_once()
    if outcome == "timeout":
        job.run.assert_not_called()
        assert poll.call_count == 1
    else:
        job.run.assert_called_once_with(await_termination=False)
        if outcome in {"blocked", "api_error"}:
            assert poll.call_count == 1
        else:
            assert poll.call_count == 2
            assert poll.call_args.kwargs == {"execution_id": 42}
    if outcome != "success":
        group.select_all.assert_not_called()


class DatasetFiles:
    """Exercise the SDK's directory upload and full destination move semantics."""

    def __init__(self, root):
        self.root = root
        (root / "Resources").mkdir(parents=True)

    def exists(self, remote):
        return (self.root / remote).exists()

    def mkdir(self, remote):
        (self.root / remote).mkdir()

    def list(self, remote, offset, limit):
        return [f"/{remote}/{p.name}" for p in sorted((self.root / remote).iterdir())][
            offset : offset + limit
        ]

    def upload(self, local, remote, **options):
        shutil.copy(local, self.root / remote / Path(local).name)

    def download(self, remote, local_path):
        shutil.copyfile(self.root / remote, local_path)

    def move(self, source, dest):
        assert not self.exists(dest)
        (self.root / source).rename(self.root / dest)

    def remove(self, remote):
        (self.root / remote).unlink()


def test_disposable_runner_recovers_ledger_snapshot_and_rejects_corruption(tmp_path, monkeypatch):
    api = DatasetFiles(tmp_path / "remote")
    first = tmp_path / "first"
    first.mkdir()
    monkeypatch.chdir(first)
    ledger = scheduled.ScheduledLedger(api, CITY, first)
    source = first / "data/collection/sample"
    source.mkdir(parents=True)
    for name in scheduled.SNAPSHOT:
        (source / name).write_text(name)
    ledger.log("run1", "started", "scheduled forecast")
    ledger.prepare(dict(run_id="run1", snapshot_id="sample", snapshot_path=str(source)))
    second = tmp_path / "second"
    second.mkdir()
    monkeypatch.chdir(second)
    resumed = scheduled.ScheduledLedger(api, CITY, second)
    assert resumed.interrupted() == ["run1"]
    resumed.restore_source("run1")
    assert Path(resumed.get("run1")["snapshot_path"], "weather.json").read_text() == "weather.json"
    resumed.log("run1", "completed", "all four agents")
    resumed.save()
    resumed.save()
    assert len(list(resumed.checkpoints.names())) == 2
    assert resumed.interrupted() == []
    (api.root / resumed.checkpoints.folder / resumed.versions[-1]).write_bytes(b"broken")
    third = tmp_path / "third"
    third.mkdir()
    with pytest.raises(scheduled.CollectionError, match="checksum"):
        scheduled.ScheduledLedger(api, CITY, third)


def test_hourly_skips_a_previously_completed_forecast(tmp_path, monkeypatch, capsys):
    project = Mock()
    api = DatasetFiles(tmp_path / "remote")
    project.get_dataset_api.return_value = api
    first = tmp_path / "first"
    first.mkdir()
    ledger = scheduled.ScheduledLedger(api, CITY, first)
    now = pd.Timestamp("2026-11-27T07:12:00Z")
    run_id = f"{CITY.city_id}_20261127T07Z"
    ledger.log(run_id, "completed", "all agents verified")
    ledger.log(run_id, "failed", "a later duplicate write failed")
    ledger.save()
    monkeypatch.setattr(
        scheduled, "pd", SimpleNamespace(Timestamp=Mock(now=Mock(return_value=now)))
    )
    graph = Mock()
    monkeypatch.setattr(scheduled, "build_graph", Mock(return_value=graph))

    second = tmp_path / "second"
    second.mkdir()
    scheduled.hourly(project, CITY, second, retry=None)

    graph.invoke.assert_not_called()
    assert list(ledger.checkpoints.names()) == ledger.versions
    assert f"{run_id}: forecast already verified" in capsys.readouterr().out


def test_native_backup_skips_forecast_verified_before_bulletin_failure(tmp_path, monkeypatch):
    api = DatasetFiles(tmp_path / "remote")
    project = Mock()
    project.get_dataset_api.return_value = api
    first = tmp_path / "first"
    first.mkdir()
    ledger = scheduled.ScheduledLedger(api, CITY, first)
    now = pd.Timestamp("2026-12-10T07:27Z")
    run_id = f"{CITY.city_id}_20261210T07Z"
    ledger.log(run_id, "forecast_completed", "192 remote forecast rows matched")
    ledger.log(run_id, "completed_with_bulletin_failure", "Forecast verified")
    ledger.save()
    monkeypatch.setattr(
        scheduled, "pd", SimpleNamespace(Timestamp=Mock(now=Mock(return_value=now)))
    )
    graph = Mock()
    monkeypatch.setattr(scheduled, "build_graph", Mock(return_value=graph))
    second = tmp_path / "second"
    second.mkdir()
    scheduled.hourly(project, CITY, second, retry=None)
    graph.invoke.assert_not_called()


def test_expired_explicit_dispatch_cannot_connect_or_forecast_next_hour(monkeypatch):
    now = pd.Timestamp("2026-12-10T08:00Z")
    monkeypatch.setattr(
        scheduled.pd, "Timestamp", Mock(wraps=pd.Timestamp, now=Mock(return_value=now))
    )
    connect = Mock()
    monkeypatch.setattr(scheduled, "connect_project", connect)
    with pytest.raises(SystemExit) as error:
        scheduled.main(
            [
                "hourly",
                "--slot-id",
                "2026-12-10T07:00:00.000Z",
                "--expires-at",
                "2026-12-10T08:00:00.000Z",
            ]
        )
    assert error.value.code == 2
    connect.assert_not_called()


def test_training_dates_reserve_18_months_for_fitting_and_recent_holdouts():
    from mosamiat.modeling.training import _training_dates

    day = pd.Timestamp("2026-12-02T14:00:00Z")

    assert _training_dates(day) == tuple(
        pd.Timestamp(day, tz="UTC")
        for day in ("2025-04-30", "2026-10-30", "2026-11-13", "2026-11-26")
    )


def test_daily_restores_same_shared_training_checkpoint(tmp_path, monkeypatch):
    project = Mock()
    api = DatasetFiles(tmp_path / "remote")
    project.get_dataset_api.return_value = api
    day = pd.Timestamp("2026-11-24", tz="UTC")
    daily_files = scheduled.Files(api, CITY, "daily_candidates")
    previous = api.root / daily_files.folder / "20261124-v2.zip"
    previous.write_bytes(b"Previous training window")

    def train(store, city, cutoff, work, output):
        assert cutoff == day
        for name in scheduled.ARTIFACTS:
            path = output / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(name)
        (output / "manifest.json").write_text(
            json.dumps(
                {
                    "sha256": {
                        name: "checksum" for name in scheduled.ARTIFACTS if name != "manifest.json"
                    }
                }
            )
        )
        return "sha"

    fit = Mock(side_effect=train)
    monkeypatch.setattr(scheduled, "train", fit)
    verify = Mock(return_value="sha")
    monkeypatch.setattr(scheduled, "verify_training", verify)
    register = Mock(side_effect=[ConnectionError(), {}])
    monkeypatch.setattr(scheduled, "register_and_promote", register)
    for attempt in (1, 2):
        work = tmp_path / str(attempt)
        work.mkdir()
        if attempt == 1:
            with pytest.raises(ConnectionError):
                scheduled.daily(project, CITY, work, day)
        else:
            scheduled.daily(project, CITY, work, day)
            assert (work / "evaluation/lstm/model.pt").read_text() == "lstm/model.pt"
    fit.assert_called_once()
    verify.assert_called_once()
    assert set(daily_files.names()) == {"20261124-v2.zip", "20261124-v3.zip"}
    assert [call.args[-1] for call in register.call_args_list] == [2020261124, 2020261124]


def test_drift_worker_registers_and_reuses_shared_artifacts(tmp_path, monkeypatch):
    from mosamiat.backfill import digest, write_json
    from mosamiat.modeling.training import TRAINERS

    project = Mock()
    project.get_dataset_api.return_value = DatasetFiles(tmp_path / "remote")
    request = "islamabad_20261127T070134Z"

    def fit(city, request, root, store):
        output = root / "candidates" / request / "evaluation"
        checksums = {}
        for name in scheduled.ARTIFACTS[1:]:
            path = output / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(name)
            checksums[name] = digest(path)
        write_json(
            output / "manifest.json",
            {
                "status": "complete",
                "families": {name: {"status": "complete"} for name in TRAINERS},
                "sha256": checksums,
            },
        )
        return scheduled.verify_training(output)

    trainer = Mock(side_effect=fit)
    register = Mock()
    monkeypatch.setattr(scheduled, "fit_candidate", trainer)
    monkeypatch.setattr(scheduled, "register_and_promote", register)
    first = scheduled.train_on_drift(project, CITY, request, tmp_path / "first")
    assert scheduled.train_on_drift(project, CITY, request, tmp_path / "retry") == first
    trainer.assert_called_once()
    assert register.call_count == 2
    assert register.call_args.args[-1] == int(pd.Timestamp("2026-11-27T07:01:34Z").timestamp())


def test_promotion_updates_serving_only_when_gate_changes_selection(tmp_path, monkeypatch):
    from mosamiat.backfill import write_json
    from mosamiat.modeling.inference import read_policy

    project = Mock()
    api = DatasetFiles(tmp_path / "remote")
    project.get_dataset_api.return_value = api
    path = tmp_path / "evaluation"
    path.mkdir()
    write_json(
        path / "manifest.json",
        {
            "status": "complete",
            "families": {"lstm": {"status": "complete"}},
        },
    )
    candidate = {"name": "lstm", "version": 7, "family": "lstm", "manifest_sha256": "a" * 64}
    policy = {
        "schema_version": 1,
        "city_id": CITY.city_id,
        "models": {"temperature_c:1": candidate},
        "error_limits": {},
    }
    monkeypatch.setattr(
        scheduled, "register_candidates", Mock(return_value=({"lstm": candidate}, {}))
    )
    monkeypatch.setattr(scheduled, "promotion", Mock(side_effect=[(policy, {}), (policy, {})]))
    scheduled.register_and_promote(project, CITY, path, 7)
    saved, checksum = read_policy(api, CITY)
    assert saved == policy
    scheduled.register_and_promote(project, CITY, path, 8)
    assert read_policy(api, CITY) == (policy, checksum)


def test_history_only_sends_new_or_revised_hours():
    from unittest.mock import MagicMock

    from mosamiat.agents.ledger import _write_verified
    from mosamiat.modeling.training import revision_keys

    store = MagicMock()
    group = store.get_or_create_feature_group.return_value
    group.primary_key = ["id"]
    group.event_time = "hour"
    group.id = None
    records = []

    def insert(rows, **kwargs):
        records.append(rows.copy())
        group.id = 42
        return None, None

    group.insert.side_effect = insert
    group.select_all.return_value.filter.return_value.read.side_effect = lambda **kw: pd.concat(
        records
    )
    hours = pd.date_range("2024-01-01", periods=13824, tz="UTC", freq="h")
    original = pd.DataFrame(dict(hour=hours, run_id="islamabad", value=range(len(hours))))

    def sync(frame):
        frame = frame.assign(id=revision_keys(frame))
        actual = _write_verified(
            store,
            frame,
            "history",
            "id",
            "hour",
            ["hour"],
            "test",
            version=2,
            reconcile=True,
            revisions=True,
        )
        pd.testing.assert_frame_equal(
            frame.sort_values("hour").reset_index(drop=True),
            actual.sort_values("hour").reset_index(drop=True),
        )

    sync(original)
    tomorrow = original.copy()
    tomorrow.hour += pd.Timedelta(days=1)
    tomorrow.value += 24
    sync(tomorrow)
    sync(tomorrow)
    tomorrow.loc[500, "value"] = -1
    sync(tomorrow)
    sync(original)
    assert [len(rows) for rows in records] == [13824, 24, 1]
    assert [len(c.args[0]) for c in group["id"].isin.call_args_list] == [24, 1]


def test_audit_preserves_failed_calls_and_drift_failure(monkeypatch):
    from mosamiat.agents import ledger

    writer = Mock()
    monkeypatch.setattr(ledger, "_write_verified", writer)
    stamp = "2026-11-27T01:00:00Z"
    bulletin = dict(run_id="a", city_id="islamabad", issued_at_utc=stamp, report_trigger="daily")
    calls = [
        dict(
            status="groq_call",
            at_utc=stamp,
            detail=json.dumps(dict(prompt=["weather"], response="", latency_ms=17, status=status)),
        )
        for status in ("failed", "ok")
    ]
    ledger.publish_audit(Mock(), bulletin, dict(monitoring_status="failed"), calls)
    writer.assert_called_once()
    row = writer.call_args.args[1].iloc[0]
    assert row.drift_status == "failed"
    assert [c["status"] for c in json.loads(row.calls_json)] == ["failed", "ok"]


def test_input_v2_keeps_raw_values_and_old_runs_keep_v1(monkeypatch):
    writer = Mock()
    monkeypatch.setattr(scheduled, "_write_verified", writer)
    payload = dict(
        input_features={"temperature_lag": 11.0},
        run_id="one",
        city_id="islamabad",
        reference_at_utc="2026-12-01T10:00Z",
        retrieved_at_utc="2026-12-01T10:01Z",
        source_sha256="a",
        evaluation_sha256="b",
    )
    scheduled.publish_inputs(Mock(), payload, reconcile=True)
    assert writer.call_args.kwargs["version"] == 1
    payload.update(
        raw_valid_at_utc="2026-12-01T09:00Z", raw_hour={"temperature_c": 11.0, "ozone": None}
    )
    scheduled.publish_inputs(Mock(), payload)
    assert writer.call_args.kwargs["version"] == 2
    row = writer.call_args.args[1].iloc[0]
    assert row.raw_temperature_c == 11 and pd.isna(row.raw_ozone)
    assert row.raw_valid_at_utc == row.reference_at_utc - pd.Timedelta(hours=1)
    assert row.raw_source_kind == "provider_forecast"
