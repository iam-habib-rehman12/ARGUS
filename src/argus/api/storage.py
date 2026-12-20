"""Relational SQLite persistence for the Argus monitoring service (PSD §27.2).

Implements the exact five entities mandated by PSD §27.2 using standard-library
`sqlite3` in WAL mode, with strict claim-boundary validation (prohibiting mechanical
fault-diagnosis or RUL claims in system alerts) and idempotent `item_uuid` /
`event_uuid` deduplication:

1. `devices` (`Device`)
2. `model_versions` (`ModelVersion`)
3. `scores` (`Score`)
4. `events` (`Event`)
5. `health_records` (`HealthRecord`)
"""

from __future__ import annotations

import csv
import io
from pathlib import Path
import sqlite3
from typing import Any, Mapping


PROHIBITED_DIAGNOSIS_TERMS = (
    "bearing fault",
    "impeller crack",
    "cavitation fault",
    "remaining useful life",
    "failure date",
    "guaranteed failure prevention",
)

PERMITTED_RECOMMENDATION = (
    "The observed machine sound is unusual relative to learned normal behaviour; "
    "inspection is recommended."
)


def _require_non_empty_str(payload: Mapping[str, Any], field: str) -> str:
    val = payload.get(field)
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"Field {field!r} must be a non-empty string")
    return val.strip()


def _require_finite_float(payload: Mapping[str, Any], field: str) -> float:
    val = payload.get(field)
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"Field {field!r} must be numeric")
    fval = float(val)
    if fval != fval or fval in (float("inf"), float("-inf")):
        raise ValueError(f"Field {field!r} must be finite")
    return fval


def _require_non_neg_int(payload: Mapping[str, Any], field: str) -> int:
    val = payload.get(field)
    if isinstance(val, bool) or not isinstance(val, int) or val < 0:
        raise ValueError(f"Field {field!r} must be a non-negative integer")
    return val


def _enforce_claim_boundary(text: str) -> str:
    lowered = text.lower()
    for term in PROHIBITED_DIAGNOSIS_TERMS:
        if term in lowered:
            raise ValueError(
                f"Prohibited fault-diagnosis/RUL claim {term!r} rejected by PSD §6 safety boundary"
            )
    return text


class MonitoringStorage:
    """SQLite relational store backing the Argus monitoring API and dashboard."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = str(db_path)
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA foreign_keys=ON;")
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS devices (
                    device_id TEXT PRIMARY KEY,
                    display_name TEXT NOT NULL,
                    machine_type TEXT NOT NULL,
                    section TEXT NOT NULL,
                    location_label TEXT NOT NULL,
                    hardware TEXT NOT NULL,
                    microphone TEXT NOT NULL,
                    software_version TEXT NOT NULL,
                    last_seen_utc REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS model_versions (
                    model_version_id TEXT PRIMARY KEY,
                    model_sha256 TEXT NOT NULL,
                    config_sha256 TEXT NOT NULL,
                    training_manifest_sha256 TEXT NOT NULL,
                    preprocessing_version TEXT NOT NULL,
                    scorer_type TEXT NOT NULL,
                    quantization_type TEXT NOT NULL,
                    threshold REAL NOT NULL,
                    deployed_at_utc REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS scores (
                    score_uuid TEXT PRIMARY KEY,
                    device_id TEXT NOT NULL,
                    model_version_id TEXT NOT NULL,
                    timestamp_utc REAL NOT NULL,
                    score REAL NOT NULL,
                    threshold REAL NOT NULL,
                    decision TEXT NOT NULL,
                    preprocessing_ms REAL NOT NULL,
                    inference_ms REAL NOT NULL,
                    peak_amplitude REAL NOT NULL DEFAULT 0.0,
                    rms_amplitude REAL NOT NULL DEFAULT 0.0,
                    clipping_detected INTEGER NOT NULL DEFAULT 0,
                    silence_detected INTEGER NOT NULL DEFAULT 0,
                    FOREIGN KEY(device_id) REFERENCES devices(device_id),
                    FOREIGN KEY(model_version_id) REFERENCES model_versions(model_version_id)
                );

                CREATE TABLE IF NOT EXISTS events (
                    event_uuid TEXT PRIMARY KEY,
                    device_id TEXT NOT NULL,
                    model_version_id TEXT NOT NULL,
                    start_timestamp_utc REAL NOT NULL,
                    end_timestamp_utc REAL NOT NULL,
                    peak_score REAL NOT NULL,
                    threshold REAL NOT NULL,
                    status TEXT NOT NULL,
                    recommendation TEXT NOT NULL,
                    operator_note TEXT,
                    acknowledged INTEGER NOT NULL DEFAULT 0,
                    FOREIGN KEY(device_id) REFERENCES devices(device_id),
                    FOREIGN KEY(model_version_id) REFERENCES model_versions(model_version_id)
                );

                CREATE TABLE IF NOT EXISTS health_records (
                    health_uuid TEXT PRIMARY KEY,
                    device_id TEXT NOT NULL,
                    timestamp_utc REAL NOT NULL,
                    cpu_percent REAL NOT NULL,
                    ram_mb REAL NOT NULL,
                    storage_free_mb REAL NOT NULL,
                    dropped_windows INTEGER NOT NULL,
                    pending_outbox_items INTEGER NOT NULL DEFAULT 0,
                    inference_errors INTEGER NOT NULL DEFAULT 0,
                    connectivity_status TEXT NOT NULL,
                    FOREIGN KEY(device_id) REFERENCES devices(device_id)
                );

                CREATE INDEX IF NOT EXISTS idx_scores_device_time
                ON scores(device_id, timestamp_utc DESC);
                CREATE INDEX IF NOT EXISTS idx_events_device_time
                ON events(device_id, start_timestamp_utc DESC);
                """
            )
            existing_cols = {
                row["name"]
                for row in self._conn.execute("PRAGMA table_info(scores)").fetchall()
            }
            if "peak_amplitude" not in existing_cols:
                self._conn.execute(
                    "ALTER TABLE scores ADD COLUMN peak_amplitude REAL NOT NULL DEFAULT 0.0"
                )
            if "rms_amplitude" not in existing_cols:
                self._conn.execute(
                    "ALTER TABLE scores ADD COLUMN rms_amplitude REAL NOT NULL DEFAULT 0.0"
                )

    def close(self) -> None:
        self._conn.close()

    def register_device(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        device_id = _require_non_empty_str(payload, "device_id")
        display_name = _require_non_empty_str(payload, "display_name")
        machine_type = _require_non_empty_str(payload, "machine_type")
        section = _require_non_empty_str(payload, "section")
        location_label = _require_non_empty_str(payload, "location_label")
        hardware = _require_non_empty_str(payload, "hardware")
        microphone = _require_non_empty_str(payload, "microphone")
        software_version = _require_non_empty_str(payload, "software_version")
        last_seen_utc = _require_finite_float(payload, "last_seen_utc")

        with self._conn:
            self._conn.execute(
                """
                INSERT INTO devices
                    (device_id, display_name, machine_type, section, location_label,
                     hardware, microphone, software_version, last_seen_utc)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(device_id) DO UPDATE SET
                    display_name = excluded.display_name,
                    machine_type = excluded.machine_type,
                    section = excluded.section,
                    location_label = excluded.location_label,
                    hardware = excluded.hardware,
                    microphone = excluded.microphone,
                    software_version = excluded.software_version,
                    last_seen_utc = MAX(devices.last_seen_utc, excluded.last_seen_utc)
                """,
                (
                    device_id,
                    display_name,
                    machine_type,
                    section,
                    location_label,
                    hardware,
                    microphone,
                    software_version,
                    last_seen_utc,
                ),
            )
        return {"device_id": device_id, "status": "registered"}

    def register_model_version(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        mv_id = _require_non_empty_str(payload, "model_version_id")
        model_sha = _require_non_empty_str(payload, "model_sha256")
        config_sha = _require_non_empty_str(payload, "config_sha256")
        manifest_sha = _require_non_empty_str(payload, "training_manifest_sha256")
        prep_ver = _require_non_empty_str(payload, "preprocessing_version")
        scorer = _require_non_empty_str(payload, "scorer_type")
        quant = _require_non_empty_str(payload, "quantization_type")
        threshold = _require_finite_float(payload, "threshold")
        deployed_at = _require_finite_float(payload, "deployed_at_utc")

        with self._conn:
            self._conn.execute(
                """
                INSERT INTO model_versions
                    (model_version_id, model_sha256, config_sha256, training_manifest_sha256,
                     preprocessing_version, scorer_type, quantization_type, threshold, deployed_at_utc)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(model_version_id) DO NOTHING
                """,
                (
                    mv_id,
                    model_sha,
                    config_sha,
                    manifest_sha,
                    prep_ver,
                    scorer,
                    quant,
                    threshold,
                    deployed_at,
                ),
            )
        return {"model_version_id": mv_id, "status": "registered"}

    def _touch_device_seen(self, device_id: str, timestamp_utc: float) -> None:
        cur = self._conn.execute(
            "UPDATE devices SET last_seen_utc = MAX(last_seen_utc, ?) WHERE device_id = ?",
            (timestamp_utc, device_id),
        )
        if cur.rowcount == 0:
            raise ValueError(f"Unknown unregistered device_id: {device_id!r}")

    def ingest_score(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        score_uuid = _require_non_empty_str(
            payload, "item_uuid" if "item_uuid" in payload else "score_uuid"
        )
        device_id = _require_non_empty_str(payload, "device_id")
        mv_id = _require_non_empty_str(payload, "model_version_id")
        ts = _require_finite_float(payload, "timestamp_utc")
        score = _require_finite_float(payload, "score")
        threshold = _require_finite_float(payload, "threshold")
        decision = "unusual_inspection_recommended" if score >= threshold else "normal"
        prep_ms = _require_finite_float(payload, "preprocessing_ms")
        inf_ms = _require_finite_float(payload, "inference_ms")
        peak_amp = (
            _require_finite_float(payload, "peak_amplitude")
            if "peak_amplitude" in payload
            else 0.0
        )
        rms_amp = (
            _require_finite_float(payload, "rms_amplitude")
            if "rms_amplitude" in payload
            else 0.0
        )
        clipped = 1 if bool(payload.get("clipping_detected", False)) else 0
        silent = 1 if bool(payload.get("silence_detected", False)) else 0

        with self._conn:
            self._touch_device_seen(device_id, ts)
            cur = self._conn.execute(
                """
                INSERT INTO scores
                    (score_uuid, device_id, model_version_id, timestamp_utc, score, threshold,
                     decision, preprocessing_ms, inference_ms, peak_amplitude, rms_amplitude,
                     clipping_detected, silence_detected)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(score_uuid) DO NOTHING
                """,
                (
                    score_uuid,
                    device_id,
                    mv_id,
                    ts,
                    score,
                    threshold,
                    decision,
                    prep_ms,
                    inf_ms,
                    peak_amp,
                    rms_amp,
                    clipped,
                    silent,
                ),
            )
        return {
            "score_uuid": score_uuid,
            "decision": decision,
            "deduplicated": cur.rowcount == 0,
        }

    def ingest_event(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        event_uuid = _require_non_empty_str(
            payload, "event_uuid" if "event_uuid" in payload else "item_uuid"
        )
        device_id = _require_non_empty_str(payload, "device_id")
        mv_id = _require_non_empty_str(payload, "model_version_id")
        start_ts = _require_finite_float(payload, "start_timestamp_utc")
        end_ts = _require_finite_float(payload, "end_timestamp_utc")
        if end_ts < start_ts:
            raise ValueError("end_timestamp_utc cannot precede start_timestamp_utc")
        peak_score = _require_finite_float(payload, "peak_score")
        threshold = _require_finite_float(payload, "threshold")
        status = _require_non_empty_str(payload, "status")
        if status not in {"open", "active", "closed", "acknowledged"}:
            raise ValueError(f"Unsupported event status {status!r}")
        raw_msg = str(payload.get("message") or payload.get("recommendation") or PERMITTED_RECOMMENDATION)
        recommendation = _enforce_claim_boundary(raw_msg)
        note = payload.get("operator_note")
        if note is not None:
            note = _enforce_claim_boundary(str(note))

        with self._conn:
            self._touch_device_seen(device_id, end_ts)
            self._conn.execute(
                """
                INSERT INTO events
                    (event_uuid, device_id, model_version_id, start_timestamp_utc, end_timestamp_utc,
                     peak_score, threshold, status, recommendation, operator_note, acknowledged)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(event_uuid) DO UPDATE SET
                    end_timestamp_utc = MAX(events.end_timestamp_utc, excluded.end_timestamp_utc),
                    peak_score = MAX(events.peak_score, excluded.peak_score),
                    status = excluded.status,
                    operator_note = COALESCE(excluded.operator_note, events.operator_note)
                """,
                (
                    event_uuid,
                    device_id,
                    mv_id,
                    start_ts,
                    end_ts,
                    peak_score,
                    threshold,
                    status,
                    recommendation,
                    note,
                    1 if status == "acknowledged" else 0,
                ),
            )
        return {"event_uuid": event_uuid, "status": status}

    def ingest_health(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        health_uuid = _require_non_empty_str(
            payload, "item_uuid" if "item_uuid" in payload else "health_uuid"
        )
        device_id = _require_non_empty_str(payload, "device_id")
        ts = _require_finite_float(payload, "timestamp_utc")
        cpu = _require_finite_float(payload, "cpu_percent")
        ram = _require_finite_float(payload, "ram_mb")
        storage = _require_finite_float(payload, "storage_free_mb")
        dropped = _require_non_neg_int(payload, "dropped_windows")
        pending = _require_non_neg_int(payload, "pending_outbox_items") if "pending_outbox_items" in payload else 0
        errors = _require_non_neg_int(payload, "inference_errors") if "inference_errors" in payload else 0
        conn_status = _require_non_empty_str(payload, "connectivity_status")

        with self._conn:
            self._touch_device_seen(device_id, ts)
            cur = self._conn.execute(
                """
                INSERT INTO health_records
                    (health_uuid, device_id, timestamp_utc, cpu_percent, ram_mb, storage_free_mb,
                     dropped_windows, pending_outbox_items, inference_errors, connectivity_status)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(health_uuid) DO NOTHING
                """,
                (
                    health_uuid,
                    device_id,
                    ts,
                    cpu,
                    ram,
                    storage,
                    dropped,
                    pending,
                    errors,
                    conn_status,
                ),
            )
        return {"health_uuid": health_uuid, "deduplicated": cur.rowcount == 0}

    def dashboard_summary(self, *, score_limit: int = 100, event_limit: int = 50) -> dict[str, Any]:
        devices = [
            dict(r)
            for r in self._conn.execute(
                "SELECT * FROM devices ORDER BY last_seen_utc DESC"
            ).fetchall()
        ]
        models = [
            dict(r)
            for r in self._conn.execute(
                "SELECT * FROM model_versions ORDER BY deployed_at_utc DESC"
            ).fetchall()
        ]
        scores = [
            dict(r)
            for r in self._conn.execute(
                "SELECT * FROM scores ORDER BY timestamp_utc DESC LIMIT ?",
                (int(score_limit),),
            ).fetchall()
        ]
        events = [
            dict(r)
            for r in self._conn.execute(
                "SELECT * FROM events ORDER BY start_timestamp_utc DESC LIMIT ?",
                (int(event_limit),),
            ).fetchall()
        ]
        latest_health = [
            dict(r)
            for r in self._conn.execute(
                """
                SELECT h.* FROM health_records h
                INNER JOIN (
                    SELECT device_id, MAX(timestamp_utc) AS max_ts
                    FROM health_records
                    GROUP BY device_id
                ) latest ON h.device_id = latest.device_id AND h.timestamp_utc = latest.max_ts
                """
            ).fetchall()
        ]
        return {
            "system_claim": PERMITTED_RECOMMENDATION,
            "devices": devices,
            "model_versions": models,
            "recent_scores": scores,
            "recent_events": events,
            "latest_health": latest_health,
        }

    def export_scores_csv(self, device_id: str | None = None) -> str:
        if device_id:
            rows = self._conn.execute(
                "SELECT * FROM scores WHERE device_id = ? ORDER BY timestamp_utc ASC",
                (device_id,),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM scores ORDER BY timestamp_utc ASC"
            ).fetchall()
        buf = io.StringIO()
        columns = [
            "score_uuid",
            "device_id",
            "model_version_id",
            "timestamp_utc",
            "score",
            "threshold",
            "decision",
            "preprocessing_ms",
            "inference_ms",
            "clipping_detected",
            "silence_detected",
        ]
        writer = csv.DictWriter(buf, fieldnames=columns, lineterminator=chr(10))
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row[col] for col in columns})
        return buf.getvalue()
