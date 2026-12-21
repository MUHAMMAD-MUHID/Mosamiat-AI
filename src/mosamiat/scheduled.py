"""Run the hourly and daily pipelines on disposable GitHub Actions workers."""

import argparse
import re
import shutil
import sqlite3
import sys
import time
from contextlib import closing
from datetime import timedelta
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile

import pandas as pd

from mosamiat.agents.graph import build_graph
from mosamiat.agents.ledger import Ledger, _write_verified
from mosamiat.agents.retraining import fit_candidate
from mosamiat.backfill import digest, write_json
from mosamiat.checkpoints import LEDGER_NAME
from mosamiat.collect import City, CollectionError
from mosamiat.hopsworks_compat import list_project_files
from mosamiat.modeling.compare import promotion
from mosamiat.modeling.inference import read_policy
from mosamiat.modeling.registry import register_candidates
from mosamiat.modeling.training import ARTIFACTS, train, verify_training
from mosamiat.storage import connect_project, read_json

SNAPSHOT = ("weather.json", "air_quality.json", "manifest.json", "hourly.csv")


def pack(directory, names, path):
    with ZipFile(path, "w", ZIP_DEFLATED) as bundle:
        for name in names:
            bundle.write(directory / name, name)


def unpack(path, names, directory, *, subset=False):
    with ZipFile(path) as bundle:
        members = bundle.namelist()
        if len(members) != len(set(members)) or (
            not set(members).issubset(names) if subset else set(members) != set(names)
        ):
            raise CollectionError("Unexpected checkpoint members")
        for name in members:
            dest = directory / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            with bundle.open(name) as source, dest.open("wb") as out:
                shutil.copyfileobj(source, out)


def pack_training(output, bundle):
    names = read_json(output / "manifest.json")["sha256"]
    pack(output, ("manifest.json", *names), bundle)


class Files:
    def __init__(self, api, city, folder):
        self.api = api
        base = f"Resources/mosamiat_{city.city_id}"
        self.folder = f"{base}/{folder}"
        for directory in (base, self.folder):
            if not api.exists(directory):
                api.mkdir(directory)

    def names(self):
        offset = 0
        while True:
            page = list_project_files(self.api, self.folder, offset=offset, limit=100)
            yield from (p.rsplit("/", 1)[-1] for p in page)
            if len(page) < 100:
                break
            offset += len(page)

    def download(self, name, path):
        self.api.download(f"{self.folder}/{name}", local_path=str(path))

    def publish(self, path, name):
        # Publish only complete bytes. Failed workers can leave an unreferenced stage file.
        with TemporaryDirectory() as tmp:
            stage = Path(tmp) / f"stage-{uuid4().hex}"
            shutil.copyfile(path, stage)
            self.api.upload(str(stage), self.folder, chunk_size=1024 * 1024, simultaneous_chunks=1)
            check = Path(tmp) / "readback"
            self.download(stage.name, check)
            if digest(check) != digest(path):
                raise CollectionError("Cloud checkpoint readback differs from upload")
            self.api.move(f"{self.folder}/{stage.name}", f"{self.folder}/{name}")


def register_and_promote(project, city, output, version):
    registry = project.get_model_registry()
    candidates, registration_failures = register_candidates(registry, city, output, version)
    training = read_json(output / "manifest.json")
    if set(candidates) | set(registration_failures) != {
        family for family, result in training["families"].items() if result["status"] == "complete"
    }:
        raise CollectionError("Registry verification did not cover each successful trainer")
    api = project.get_dataset_api()
    policy, previous_hash = read_policy(api, city)
    updated, scores = (policy, {})
    if training["status"] == "complete" and not registration_failures:
        updated, scores = promotion(registry, city, output, candidates, policy)
    changed = updated is not None and updated["models"] != (policy or {}).get("models", {})
    with TemporaryDirectory() as temp:
        path = Path(temp) / "report.json"
        write_json(
            path,
            {
                "version": version,
                "training": training["families"],
                "registered": candidates,
                "registration_failures": registration_failures,
                "incumbent_policy_sha256": previous_hash,
                "validation": scores,
                "proposed_policy": updated if changed else None,
            },
        )
        reports = Files(api, city, "training_reports")
        name = f"training-{version}-{digest(path)}.json"
        if name not in reports.names():
            reports.publish(path, name)
        if changed:
            if read_policy(api, city)[1] != previous_hash:
                raise CollectionError("Active selection changed during validation; retry the run")
            path = Path(temp) / "policy.json"
            write_json(path, updated)
            Files(api, city, "serving").publish(
                path, f"policy-{time.time_ns():020d}-{digest(path)}.json"
            )
            print(f"Published serving selection from training version {version}")
    if training["status"] != "complete":
        raise CollectionError("Training was incomplete; successful registrations were retained")
    if registration_failures:
        raise CollectionError(
            "Registry verification failed; successful registrations were retained"
        )


class ScheduledLedger(Ledger):
    def __init__(self, api, city, directory):
        self.checkpoints = Files(api, city, "ledgers")
        self.snapshots = Files(api, city, "snapshots")
        self.versions = sorted(n for n in self.checkpoints.names() if LEDGER_NAME.fullmatch(n))
        if self.versions:
            name = self.versions[-1]
            bundle = directory / "restore.zip"
            self.checkpoints.download(name, bundle)
            if digest(bundle) != LEDGER_NAME.fullmatch(name)[2]:
                raise CollectionError("Cloud ledger checksum mismatch")
            unpack(bundle, ("ledger.sqlite3",), directory)
        super().__init__(directory / "ledger.sqlite3")

    def save(self):
        with TemporaryDirectory() as tmp:
            bundle = Path(tmp) / "ledger.zip"
            # Ledger methods close their SQLite connections before returning.
            pack(self.path.parent, (self.path.name,), bundle)
            seq = int(LEDGER_NAME.fullmatch(self.versions[-1])[1]) + 1 if self.versions else 1
            name = f"ledger-{seq:010d}-{digest(bundle)}.zip"
            self.checkpoints.publish(bundle, name)
            self.versions.append(name)
        # Keep the last two verified generations in this scheduler's checkpoint folder.
        for old in self.versions[:-2]:
            self.checkpoints.api.remove(f"{self.checkpoints.folder}/{old}")
        self.versions = self.versions[-2:]

    def prepare(self, payload):
        path = Path(payload["snapshot_path"])
        with TemporaryDirectory() as tmp:
            bundle = Path(tmp) / "source.zip"
            pack(path, SNAPSHOT, bundle)
            self.snapshots.publish(bundle, f"{path.name}.zip")
        # Store a portable path that also works on the next runner.
        payload["snapshot_path"] = str(Path("data/collection") / path.name)
        result = super().prepare(payload)
        self.save()
        return result

    def restore_source(self, run_id):
        payload = self.get(run_id)
        if payload:
            name = payload["snapshot_id"]
            if not re.fullmatch(r"[a-zA-Z0-9_-]+", name):
                raise CollectionError("Invalid checkpoint snapshot ID")
            with TemporaryDirectory() as tmp:
                bundle = Path(tmp) / "source.zip"
                self.snapshots.download(f"{name}.zip", bundle)
                unpack(bundle, SNAPSHOT, Path("data/collection") / name)

    def interrupted(self):
        with closing(sqlite3.connect(self.path)) as db:
            return [
                row[0]
                for row in db.execute("""
                    SELECT runs.run_id FROM runs WHERE
                    (SELECT status FROM events WHERE events.run_id = runs.run_id
                     ORDER BY rowid DESC LIMIT 1)
                    NOT IN ('completed', 'completed_with_bulletin_failure', 'failed')
                    ORDER BY runs.rowid
                """)
            ]


def publish_inputs(store, payload, *, reconcile=False):
    frame = pd.DataFrame([payload["input_features"]], dtype=float)
    frame = frame.assign(
        run_id=payload["run_id"],
        city_id=payload["city_id"],
        reference_at_utc=pd.Timestamp(payload["reference_at_utc"]),
        retrieved_at_utc=pd.Timestamp(payload["retrieved_at_utc"]),
        source_sha256=payload["source_sha256"],
        evaluation_sha256=payload["evaluation_sha256"],
    )
    version = 1
    timestamps = ["reference_at_utc", "retrieved_at_utc"]
    if "raw_hour" in payload:
        version = 2
        raw = pd.DataFrame([payload["raw_hour"]], dtype=float).add_prefix("raw_")
        frame = pd.concat([frame, raw], axis=1)
        frame["raw_valid_at_utc"] = pd.Timestamp(payload["raw_valid_at_utc"])
        frame["raw_source_kind"] = "provider_forecast"
        timestamps.append("raw_valid_at_utc")
    _write_verified(
        store,
        frame,
        "mosamiat_hourly_features",
        "run_id",
        "reference_at_utc",
        timestamps,
        "Past-only feature row used by the forecast model.",
        version=version,
        reconcile=reconcile,
    )


def train_on_drift(project, city, request, root):
    candidates = Files(project.get_dataset_api(), city, "drift_candidates")
    name = request + "-v2.zip"
    output = root / "candidates" / request / "evaluation"
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "candidate.zip"
        if name in candidates.names():
            candidates.download(name, path)
            unpack(path, ARTIFACTS, output, subset=True)
            checksum = verify_training(output)
        else:
            checksum = fit_candidate(city, request, root, project.get_feature_store())
            pack_training(output, path)
            candidates.publish(path, name)
        issued = pd.to_datetime(request.rsplit("_", 1)[1], format="%Y%m%dT%H%M%SZ", utc=True)
        register_and_promote(project, city, output, int(issued.timestamp()))
        return checksum


def dispatch_reference(slot_id, expires_at, now):
    reference, expiry = (pd.Timestamp(value) for value in (slot_id, expires_at))
    if (
        reference.tz is None
        or expiry.tz is None
        or reference.utcoffset() != timedelta(0)
        or expiry.utcoffset() != timedelta(0)
    ):
        raise CollectionError("Expected a current UTC hour and expiry at the next hour")
    reference = reference.tz_convert("UTC")
    if reference.floor("h") != reference or expiry != reference + timedelta(hours=1):
        raise CollectionError("Expected a current UTC hour and expiry at the next hour")
    if not reference <= now < expiry:
        raise CollectionError("Dispatch hour is inactive")
    return reference


def backup_reference(now):
    """Most recent 00:27 or 12:27 UTC cron, even if GitHub starts hours late."""
    return (now.tz_convert("UTC") - timedelta(minutes=27)).floor("12h")


def hourly(project, city, work, retry, *, reference=None):
    ledger = ScheduledLedger(project.get_dataset_api(), city, work)
    trainer = partial(train_on_drift, project)
    app = build_graph(
        city,
        ledger,
        lambda: project,
        publish_inputs=publish_inputs,
        trainer=trainer,
        checkpoint_forecast=ledger.save,
        batch_audit=True,
    )

    def issue(run_id, reference, replay, *, expires_at=None):
        if expires_at is not None and any(
            event["status"] in {"forecast_completed", "completed"}
            or (
                event["status"] == "verified"
                and event["detail"] == "192 remote forecast rows matched"
            )
            for event in ledger.history(ledger.path, run_id)
        ):
            print(f"{run_id}: forecast already verified")
            return
        if expires_at is not None and pd.Timestamp.now(tz="UTC") >= expires_at:
            print(f"::error::{run_id}: forecast hour expired without a verified forecast")
            raise CollectionError("Cannot issue a new forecast for an expired hour")
        ledger.restore_source(run_id)
        ledger.log(run_id, "started", "scheduled retry" if replay else "scheduled forecast")
        try:
            state = app.invoke(
                dict(
                    run_id=run_id,
                    reference_at_utc=reference.isoformat(),
                    retry=replay,
                    expires_at=expires_at.isoformat() if expires_at is not None else None,
                )
            )
            if state.get("bulletin_status") == "publish_failed":
                ledger.log(run_id, "completed_with_bulletin_failure", "Forecast verified")
            else:
                ledger.log(
                    run_id, "completed", "Hourly graph finished; see drift and retraining events"
                )
        except Exception as error:
            ledger.log(run_id, "failed", type(error).__name__)
            raise
        finally:
            ledger.save()
        print(f"{run_id}: verified {len(state['payload']['forecasts'])} forecast rows")

    if retry:
        payload = ledger.get(retry)
        if payload is None:
            raise CollectionError("Requested forecast is missing from the scheduled ledger")
        issue(retry, pd.Timestamp(payload["reference_at_utc"]), True)
        return

    explicit = reference is not None
    if reference is None:
        reference = pd.Timestamp.now(tz="UTC").floor("h")
    current_id = f"{city.city_id}_{reference:%Y%m%dT%HZ}"
    expiry = reference + timedelta(hours=1)
    issue(current_id, reference, ledger.get(current_id) is not None, expires_at=expiry)
    if not explicit:
        # A manual run without a slot can also recover one older checkpoint.
        pending = [run_id for run_id in ledger.interrupted() if run_id != current_id]
        if pending:
            run_id = pending[-1]
            payload = ledger.get(run_id)
            try:
                issue(run_id, pd.Timestamp(payload["reference_at_utc"]), True)
            except Exception as error:
                print(f"::warning::{run_id}: checkpoint recovery failed ({type(error).__name__})")


def daily(project, city, work, day):
    files = Files(project.get_dataset_api(), city, "daily_candidates")
    name = f"{day:%Y%m%d}-v3.zip"
    bundle = work / name
    output = work / "evaluation"
    if name in files.names():
        files.download(name, bundle)
        unpack(bundle, ARTIFACTS, output, subset=True)
        sha = verify_training(output)
    else:
        sha = train(project.get_feature_store(), city, day, work, output)
        pack_training(output, bundle)
        files.publish(bundle, name)
    # Keep the longer-window candidates separate from existing daily models.
    version = 2_000_000_000 + int(day.strftime("%Y%m%d"))
    register_and_promote(project, city, output, version)
    print(f"Verified daily training evaluation {day:%Y%m%d}, manifest {sha}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    hourly_args = modes.add_parser("hourly")
    hourly_args.add_argument("--retry", metavar="RUN_ID")
    hourly_args.add_argument("--slot-id")
    hourly_args.add_argument("--expires-at")
    modes.add_parser("backup")
    modes.add_parser("daily")
    args = parser.parse_args(argv)
    reference = None
    if args.mode == "backup":
        reference = backup_reference(pd.Timestamp.now(tz="UTC"))
    if args.mode == "hourly" and (args.slot_id is not None or args.expires_at is not None):
        if args.retry or not args.slot_id or not args.expires_at:
            parser.error("--slot-id and --expires-at must be supplied together without --retry")
        try:
            reference = dispatch_reference(
                args.slot_id, args.expires_at, pd.Timestamp.now(tz="UTC")
            )
        except (ValueError, OverflowError):
            parser.error("Invalid or expired UTC dispatch slot")
    city = City.load(Path("configs/city.toml"))
    try:
        project = connect_project()
        # The pinned SDK sends REST requests with no transport timeout by default.
        from hopsworks_common import client

        session = client.get_instance()._session
        session.send = partial(session.send, timeout=(60, 120))
        with TemporaryDirectory() as tmp:
            if args.mode == "daily":
                daily(project, city, Path(tmp), pd.Timestamp.now(tz="UTC").normalize())
            elif args.mode == "backup":
                hourly(project, city, Path(tmp), None, reference=reference)
            else:
                hourly(project, city, Path(tmp), args.retry, reference=reference)
    except Exception as error:
        # SDK exception text can contain authentication information.
        print(f"{args.mode} pipeline failed ({type(error).__name__})", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
