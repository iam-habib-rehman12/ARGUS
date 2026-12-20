"""Durable SQLite WAL outbox queue and bounded-retry syncer for offline edge resilience (PSD §26).

Ensures the edge device continues anomaly detection and event persistence during
arbitrarily long backend/Wi-Fi outages:

- Uses Python's standard-library `sqlite3` in WAL mode (`PRAGMA journal_mode=WAL`) so
  records survive abrupt power loss with zero external broker dependencies;
- Assigns every score, event, and health payload an idempotent `item_uuid` (`UNIQUE`);
- Bounds disk consumption via `max_pending_items` ring eviction (dropping oldest
  low-priority `score`/`health` items first while protecting `event` alerts!);
- Implements exponential backoff (`base_backoff_s * 2**(attempts - 1)`) capped at
  `max_backoff_s`, syncing batches through a pluggable HTTP / ASGI transport callable.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import sqlite3
from typing import Any, Callable, Mapping
import urllib.error
import urllib.request


VALID_KINDS = frozenset({"score", "event", "health"})


@dataclass(frozen=True)
class OutboxItem:
    item_uuid: str
    kind: str
    payload: Mapping[str, Any]
    created_at_utc: float
    attempts: int
    next_attempt_utc: float
    last_error: str | None


@dataclass(frozen=True)
class SyncBatchResult:
    attempted: int
    delivered: int
    failed: int
    remaining_pending: int


class EdgeSQLiteOutbox:
    """Bounded, crash-safe SQLite outbox queue for edge telemetry and anomaly events."""

    def __init__(
        self,
        db_path: Path | str,
        *,
        max_pending_items: int = 10_000,
        base_backoff_seconds: float = 2.0,
        max_backoff_seconds: float = 300.0,
    ) -> None:
        if max_pending_items < 10:
            raise ValueError("max_pending_items must be at least 10")
        if base_backoff_seconds <= 0 or max_backoff_seconds < base_backoff_seconds:
            raise ValueError("Invalid backoff configuration")

        self.db_path = str(db_path)
        self.max_pending_items = int(max_pending_items)
        self.base_backoff_seconds = float(base_backoff_seconds)
        self.max_backoff_seconds = float(max_backoff_seconds)

        self._conn = sqlite3.connect(self.db_path)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS outbox_queue (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    item_uuid TEXT NOT NULL UNIQUE,
                    kind TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at_utc REAL NOT NULL,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    next_attempt_utc REAL NOT NULL,
                    delivered INTEGER NOT NULL DEFAULT 0,
                    last_error TEXT
                );
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_outbox_pending
                ON outbox_queue(delivered, next_attempt_utc, id);
                """
            )

    def close(self) -> None:
        self._conn.close()

    def enqueue(
        self,
        *,
        item_uuid: str,
        kind: str,
        payload: Mapping[str, Any],
        now_utc: float,
    ) -> bool:
        """Idempotently enqueue or update an item (`True` if newly inserted, `False` if updated/deduped)."""
        if not item_uuid.strip():
            raise ValueError("item_uuid must be non-empty")
        if kind not in VALID_KINDS:
            raise ValueError(f"Unsupported outbox kind {kind!r}; expected {sorted(VALID_KINDS)}")

        serialized = json.dumps(dict(payload), sort_keys=True, separators=(",", ":"), allow_nan=False)
        inserted = False
        with self._conn:
            existing = self._conn.execute(
                "SELECT id, delivered, payload_json FROM outbox_queue WHERE item_uuid = ?",
                (item_uuid,),
            ).fetchone()
            if existing is None:
                self._conn.execute(
                    """
                    INSERT INTO outbox_queue
                        (item_uuid, kind, payload_json, created_at_utc, attempts, next_attempt_utc, delivered)
                    VALUES (?, ?, ?, ?, 0, ?, 0)
                    """,
                    (item_uuid, kind, serialized, float(now_utc), float(now_utc)),
                )
                inserted = True
            elif kind == "event" and existing["payload_json"] != serialized:
                # An active anomaly episode updated its end_timestamp / peak_score / status: re-queue update
                self._conn.execute(
                    """
                    UPDATE outbox_queue
                    SET payload_json = ?, delivered = 0, next_attempt_utc = ?
                    WHERE item_uuid = ?
                    """,
                    (serialized, float(now_utc), item_uuid),
                )
            self._enforce_capacity()
        return inserted

    def _enforce_capacity(self) -> None:
        row = self._conn.execute(
            "SELECT COUNT(*) AS cnt FROM outbox_queue WHERE delivered = 0"
        ).fetchone()
        pending = int(row["cnt"])
        overflow = pending - self.max_pending_items
        if overflow <= 0:
            return
        # Evict oldest non-event telemetry first; evict oldest events only if queue is 100% events
        self._conn.execute(
            """
            DELETE FROM outbox_queue
            WHERE id IN (
                SELECT id FROM outbox_queue
                WHERE delivered = 0
                ORDER BY CASE WHEN kind = 'event' THEN 1 ELSE 0 END ASC, id ASC
                LIMIT ?
            )
            """,
            (overflow,),
        )

    def pending_count(self) -> int:
        row = self._conn.execute(
            "SELECT COUNT(*) AS cnt FROM outbox_queue WHERE delivered = 0"
        ).fetchone()
        return int(row["cnt"])

    def fetch_ready(self, *, now_utc: float, limit: int = 50) -> tuple[OutboxItem, ...]:
        rows = self._conn.execute(
            """
            SELECT item_uuid, kind, payload_json, created_at_utc, attempts, next_attempt_utc, last_error
            FROM outbox_queue
            WHERE delivered = 0 AND next_attempt_utc <= ?
            ORDER BY CASE WHEN kind = 'event' THEN 0 ELSE 1 END ASC, id ASC
            LIMIT ?
            """,
            (float(now_utc), int(limit)),
        ).fetchall()
        return tuple(
            OutboxItem(
                item_uuid=str(r["item_uuid"]),
                kind=str(r["kind"]),
                payload=json.loads(r["payload_json"]),
                created_at_utc=float(r["created_at_utc"]),
                attempts=int(r["attempts"]),
                next_attempt_utc=float(r["next_attempt_utc"]),
                last_error=r["last_error"],
            )
            for r in rows
        )

    def sync_once(
        self,
        sender: Callable[[OutboxItem], bool],
        *,
        now_utc: float,
        batch_limit: int = 50,
    ) -> SyncBatchResult:
        """Attempt delivery of ready items through `sender(item) -> True`; apply bounded backoff on failure."""
        ready = self.fetch_ready(now_utc=now_utc, limit=batch_limit)
        delivered = 0
        failed = 0

        for item in ready:
            try:
                ok = bool(sender(item))
                err_msg: str | None = None if ok else "sender_returned_false"
            except Exception as exc:
                ok = False
                err_msg = f"{type(exc).__name__}: {exc}"[:250]

            with self._conn:
                if ok:
                    self._conn.execute(
                        """
                        UPDATE outbox_queue
                        SET delivered = 1, attempts = attempts + 1, last_error = NULL
                        WHERE item_uuid = ?
                        """,
                        (item.item_uuid,),
                    )
                    delivered += 1
                else:
                    new_attempts = item.attempts + 1
                    delay = min(
                        self.base_backoff_seconds * (2 ** (new_attempts - 1)),
                        self.max_backoff_seconds,
                    )
                    self._conn.execute(
                        """
                        UPDATE outbox_queue
                        SET attempts = ?, next_attempt_utc = ?, last_error = ?
                        WHERE item_uuid = ?
                        """,
                        (new_attempts, float(now_utc) + delay, err_msg, item.item_uuid),
                    )
                    failed += 1

        return SyncBatchResult(
            attempted=len(ready),
            delivered=delivered,
            failed=failed,
            remaining_pending=self.pending_count(),
        )


def make_http_json_sender(
    base_url: str,
    *,
    timeout_seconds: float = 5.0,
) -> Callable[[OutboxItem], bool]:
    """Standard-library HTTP JSON sender targeting the Argus ingestion endpoints."""
    root = base_url.rstrip("/")
    routes = {
        "score": f"{root}/api/v1/scores",
        "event": f"{root}/api/v1/events",
        "health": f"{root}/api/v1/health",
    }

    def _send(item: OutboxItem) -> bool:
        url = routes[item.kind]
        body = json.dumps(
            {"item_uuid": item.item_uuid, **dict(item.payload)},
            sort_keys=True,
            allow_nan=False,
        ).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
                return 200 <= int(resp.status) < 300
        except urllib.error.HTTPError as err:
            raise RuntimeError(f"HTTP {err.code}") from err

    return _send
