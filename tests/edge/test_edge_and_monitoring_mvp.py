"""End-to-end tests for edge audio streaming, episode debouncing, offline SQLite outbox,
monitoring API contracts, claim-boundary enforcement, and dashboard HTML/CSV views.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
SCRIPTS_ROOT = PROJECT_ROOT / "scripts"
for candidate in (SRC_ROOT, SCRIPTS_ROOT):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from argus.api.service import MonitoringApp  # noqa: E402
from argus.api.storage import MonitoringStorage, PERMITTED_RECOMMENDATION  # noqa: E402
from argus.edge.outbox import EdgeSQLiteOutbox, OutboxItem  # noqa: E402
from argus.edge.streaming import (  # noqa: E402
    DEFAULT_RECORDING_SAMPLES,
    EpisodeDebouncer,
    StreamingAudioBuffer,
)
import run_edge_stream_demo  # noqa: E402


class EdgeStreamingAndMonitoringMvpTest(unittest.TestCase):
    def test_streaming_buffer_emits_10s_slices_and_invalidates_across_dropped_chunks(self) -> None:
        buf = StreamingAudioBuffer(device_id="pi4-pump-01", section="00")
        t = np.arange(80_000, dtype=np.float32) / 16_000.0
        half_clip = (0.25 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)

        # First 5s chunk (seq 0): buffered, not yet 10s
        self.assertEqual(buf.push_chunk(half_clip, timestamp_utc=1000.0, sequence_index=0), ())
        # Simulate dropped chunk (seq 2 instead of seq 1): prior 5s must be discarded!
        self.assertEqual(buf.push_chunk(half_clip, timestamp_utc=1010.0, sequence_index=2), ())
        # Next contiguous 5s chunk (seq 3): completes a clean 10s recording starting at 1010.0
        emitted = buf.push_chunk(half_clip, timestamp_utc=1015.0, sequence_index=3)
        self.assertEqual(len(emitted), 1)
        rec = emitted[0]
        self.assertEqual(rec.samples_float32.shape, (DEFAULT_RECORDING_SAMPLES,))
        self.assertAlmostEqual(rec.start_timestamp_utc, 1010.0)
        self.assertAlmostEqual(rec.end_timestamp_utc, 1020.0)
        self.assertFalse(rec.clipping_detected)
        self.assertFalse(rec.silence_detected)

        health = buf.health_snapshot()
        self.assertEqual(health.dropped_chunk_gaps, 1)
        self.assertEqual(health.discarded_gap_samples, 80_000)
        self.assertEqual(health.recordings_emitted, 1)
        self.assertAlmostEqual(health.usable_audio_seconds, 10.0)

    def test_episode_debouncer_k_of_n_hysteresis_and_false_alarms_per_hour(self) -> None:
        debouncer = EpisodeDebouncer(
            device_id="pi4-pump-01",
            section="01",
            model_version_id="b5-cosine-5nn-int8-v1",
            threshold=0.50,
            trigger_k=2,
            window_n=3,
            clear_below_count=2,
            cooldown_recordings=1,
            recording_hop_seconds=10.0,
        )
        # Single transient spike above 0.50 does NOT trigger an episode (1-of-3 < 2-of-3)
        self.assertIsNone(
            debouncer.observe(score=0.72, start_timestamp_utc=0.0, end_timestamp_utc=10.0)
        )
        self.assertIsNone(
            debouncer.observe(score=0.30, start_timestamp_utc=10.0, end_timestamp_utc=20.0)
        )
        # Second spike within 3-recording window triggers 2-of-3 episode!
        opened = debouncer.observe(score=0.81, start_timestamp_utc=20.0, end_timestamp_utc=30.0)
        self.assertIsNotNone(opened)
        assert opened is not None
        self.assertEqual(opened.status, "open")
        self.assertAlmostEqual(opened.start_timestamp_utc, 0.0)
        self.assertAlmostEqual(opened.peak_score, 0.81)
        self.assertEqual(opened.message, PERMITTED_RECOMMENDATION)

        # Two consecutive normal scores close the episode
        self.assertIsNone(
            debouncer.observe(score=0.25, start_timestamp_utc=30.0, end_timestamp_utc=40.0)
        )
        closed = debouncer.observe(score=0.22, start_timestamp_utc=40.0, end_timestamp_utc=50.0)
        self.assertIsNotNone(closed)
        assert closed is not None
        self.assertEqual(closed.status, "closed")
        self.assertEqual(closed.event_uuid, opened.event_uuid)

        # Pad to 360 recordings = 3600s = 1.0 usable hour with 1 false-alarm episode
        for idx in range(5, 360):
            debouncer.observe(
                score=0.15,
                start_timestamp_utc=idx * 10.0,
                end_timestamp_utc=(idx + 1) * 10.0,
            )
        self.assertAlmostEqual(debouncer.usable_hours, 1.0)
        self.assertAlmostEqual(debouncer.false_alarms_per_hour(), 1.0)

    def test_end_to_end_offline_outbox_resilience_idempotency_and_dashboard_api(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            outbox = EdgeSQLiteOutbox(
                tmp_dir / "edge_outbox.sqlite3",
                max_pending_items=20,
                base_backoff_seconds=5.0,
            )
            storage = MonitoringStorage(tmp_dir / "backend.sqlite3")
            api = MonitoringApp(storage)
            try:
                # 1. Health check & empty dashboard render
                code, _, body = api.handle("GET", "/api/v1/healthz")
                self.assertEqual(code, 200)
                self.assertEqual(json.loads(body)["status"], "ok")

                # 2. Register device and frozen model version
                code, _, _ = api.handle(
                    "POST",
                    "/api/v1/devices",
                    json_body={
                        "device_id": "pi4-jamshoro-01",
                        "display_name": "Pump Station A",
                        "machine_type": "pump",
                        "section": "00",
                        "location_label": "MUET Lab Bench 1",
                        "hardware": "Raspberry Pi 4B 2GB",
                        "microphone": "USB Mono PCM16",
                        "software_version": "0.1.0",
                        "last_seen_utc": 1000.0,
                    },
                )
                self.assertEqual(code, 201)

                code, _, _ = api.handle(
                    "POST",
                    "/api/v1/models",
                    json_body={
                        "model_version_id": "b5-cosine-5nn-static-int8-v1",
                        "model_sha256": "a" * 64,
                        "config_sha256": "b" * 64,
                        "training_manifest_sha256": "c" * 64,
                        "preprocessing_version": "mimii-due-pump-features-v1",
                        "scorer_type": "parent_distinct_cosine_5nn",
                        "quantization_type": "static_int8_encoder_int8_bank",
                        "threshold": 0.4125,
                        "deployed_at_utc": 1000.0,
                    },
                )
                self.assertEqual(code, 201)

                # 3. Enqueue score, event, and health while backend is OFFLINE
                outbox.enqueue(
                    item_uuid="score-0001",
                    kind="score",
                    payload={
                        "device_id": "pi4-jamshoro-01",
                        "model_version_id": "b5-cosine-5nn-static-int8-v1",
                        "timestamp_utc": 1010.0,
                        "score": 0.521,
                        "threshold": 0.4125,
                        "preprocessing_ms": 8.1,
                        "inference_ms": 4.9,
                    },
                    now_utc=1010.0,
                )
                outbox.enqueue(
                    item_uuid="event-0001",
                    kind="event",
                    payload={
                        "event_uuid": "event-0001",
                        "device_id": "pi4-jamshoro-01",
                        "model_version_id": "b5-cosine-5nn-static-int8-v1",
                        "start_timestamp_utc": 1000.0,
                        "end_timestamp_utc": 1020.0,
                        "peak_score": 0.521,
                        "threshold": 0.4125,
                        "status": "open",
                        "message": PERMITTED_RECOMMENDATION,
                    },
                    now_utc=1020.0,
                )
                outbox.enqueue(
                    item_uuid="health-0001",
                    kind="health",
                    payload={
                        "device_id": "pi4-jamshoro-01",
                        "timestamp_utc": 1020.0,
                        "cpu_percent": 14.2,
                        "ram_mb": 46.5,
                        "storage_free_mb": 12400.0,
                        "dropped_windows": 0,
                        "pending_outbox_items": 2,
                        "connectivity_status": "reconnected",
                    },
                    now_utc=1020.0,
                )
                self.assertEqual(outbox.pending_count(), 3)

                # Simulate network failure: items stay queued with exponential backoff
                offline_res = outbox.sync_once(
                    lambda _item: (_ for _ in ()).throw(ConnectionError("Wi-Fi down")),
                    now_utc=1020.0,
                )
                self.assertEqual(offline_res.failed, 3)
                self.assertEqual(offline_res.remaining_pending, 3)
                # Before backoff expires (t=1022 < 1025), 0 items are retried
                early_res = outbox.sync_once(lambda _item: True, now_utc=1022.0)
                self.assertEqual(early_res.attempted, 0)

                # 4. Reconnect at t=1026: deliver through MonitoringApp router
                routes = {
                    "score": "/api/v1/scores",
                    "event": "/api/v1/events",
                    "health": "/api/v1/health",
                }

                def local_asgi_sender(item: OutboxItem) -> bool:
                    st, _, _ = api.handle(
                        "POST",
                        routes[item.kind],
                        json_body={"item_uuid": item.item_uuid, **dict(item.payload)},
                    )
                    return 200 <= st < 300

                online_res = outbox.sync_once(local_asgi_sender, now_utc=1026.0)
                self.assertEqual(online_res.delivered, 3)
                self.assertEqual(online_res.remaining_pending, 0)

                # 5. Verify idempotent duplicate replay returns 200 deduplicated=True
                dup_code, _, dup_body = api.handle(
                    "POST",
                    "/api/v1/scores",
                    json_body={
                        "item_uuid": "score-0001",
                        "device_id": "pi4-jamshoro-01",
                        "model_version_id": "b5-cosine-5nn-static-int8-v1",
                        "timestamp_utc": 1010.0,
                        "score": 0.521,
                        "threshold": 0.4125,
                        "preprocessing_ms": 8.1,
                        "inference_ms": 4.9,
                    },
                )
                self.assertEqual(dup_code, 200)
                self.assertTrue(json.loads(dup_body)["deduplicated"])

                # 6. Verify PSD §6 safety boundary rejects fault-diagnosis / RUL claims
                bad_code, _, bad_body = api.handle(
                    "POST",
                    "/api/v1/events",
                    json_body={
                        "event_uuid": "event-bad",
                        "device_id": "pi4-jamshoro-01",
                        "model_version_id": "b5-cosine-5nn-static-int8-v1",
                        "start_timestamp_utc": 1030.0,
                        "end_timestamp_utc": 1040.0,
                        "peak_score": 0.9,
                        "threshold": 0.4125,
                        "status": "open",
                        "message": "Detected severe bearing fault; remaining useful life 4 days.",
                    },
                )
                self.assertEqual(bad_code, 422)
                self.assertIn("Prohibited", json.loads(bad_body)["error"])

                # 7. Verify HTML dashboard & CSV export
                dash_code, dash_type, dash_html = api.handle("GET", "/")
                self.assertEqual(dash_code, 200)
                self.assertIn("text/html", dash_type)
                self.assertIn("Pump Station A", str(dash_html))
                self.assertIn("inspection is recommended", str(dash_html))
                self.assertIn("<svg", str(dash_html))

                csv_code, csv_type, csv_text = api.handle("GET", "/api/v1/export/scores.csv")
                self.assertEqual(csv_code, 200)
                self.assertIn("text/csv", csv_type)
                self.assertIn("score-0001,pi4-jamshoro-01", str(csv_text))
            finally:
                outbox.close()
                storage.close()

    def test_edge_monitoring_agent_streams_wav_chunks_to_int8_detector_and_dashboard(self) -> None:
        receipt = run_edge_stream_demo.run_generated_end_to_end_demo()
        self.assertEqual(receipt["status"], "completed")
        self.assertEqual(receipt["slices_scored"], 6)
        self.assertGreaterEqual(receipt["slices_above_threshold"], 2)
        self.assertEqual(receipt["closed_episode_count"], 1)
        self.assertEqual(receipt["pending_outbox_items"], 0)
        self.assertEqual(receipt["dashboard_http_status"], 200)
        self.assertTrue(receipt["dashboard_contains_svg_timeline"])
        self.assertEqual(receipt["persisted_score_count"], 6)
        self.assertEqual(receipt["persisted_event_count"], 1)


if __name__ == "__main__":
    unittest.main()
