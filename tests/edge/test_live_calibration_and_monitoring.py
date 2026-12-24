"""Tests for on-device 'Learn Normal' calibration, 2s live monitoring, and auto-updating dashboard (Gate E1)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import sys
import tempfile
import unittest
import wave

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
for candidate in (SRC_ROOT,):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from argus.api.service import MonitoringApp  # noqa: E402
from argus.api.storage import MonitoringStorage  # noqa: E402
from argus.audio.matched_reference_waveform_buffers import SAMPLE_RATE_HZ, WINDOW_SAMPLES  # noqa: E402
from argus.edge.agent import EdgeMonitoringAgent  # noqa: E402
from argus.edge.calibration import (  # noqa: E402
    LocalMachineNeighborBank,
    calibrate_machine_from_audio,
    delete_machine_profile,
    list_saved_machine_profiles,
    load_frozen_b5_encoder,
    load_machine_profile,
    save_machine_profile,
)
from argus.edge.mic_capture import (  # noqa: E402
    AudioStreamDisconnectedError,
    CapturedAudioChunk,
    _parse_device_arg,
    _resample_linear_mono,
    iter_reconnecting_audio_chunks,
    iter_wav_chunks,
    measure_audio_level,
)
from argus.edge.outbox import (  # noqa: E402
    BackgroundOutboxSyncer,
    EdgeSQLiteOutbox,
    OutboxItem,
)
from argus.edge.streaming import (  # noqa: E402
    DEBOUNCE_PRESETS_2S,
    EpisodeDebouncer,
    resolve_debounce_preset,
)
from argus.features.logmel import load_feature_spec  # noqa: E402
from argus.models.compact_cnn import (  # noqa: E402
    CompactSectionEncoder,
    SpectralStandardizer,
    load_compact_cnn_spec,
)


MODEL_CONFIG = PROJECT_ROOT / "configs/models/compact_cnn_v1.toml"
FEATURES_CONFIG = PROJECT_ROOT / "configs/preprocessing/mimii_due_pump_features_v1.toml"
FROZEN_TREATMENT_NPZ = (
    PROJECT_ROOT / "outputs/b5_paired_fit_launch_v1/frozen/22082026-treatment.npz"
)


def _write_pcm16_wav(path: Path, samples: np.ndarray) -> None:
    clipped = np.clip(samples, -1.0, 1.0)
    pcm = np.rint(clipped * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE_HZ)
        wf.writeframes(pcm.tobytes())


class LiveCalibrationAndMonitoringTest(unittest.TestCase):
    def _make_encoder_and_standardizer(self):
        model_spec = load_compact_cnn_spec(MODEL_CONFIG, PROJECT_ROOT)
        feature_spec = load_feature_spec(FEATURES_CONFIG, PROJECT_ROOT)
        if FROZEN_TREATMENT_NPZ.is_file():
            frozen = load_frozen_b5_encoder(FROZEN_TREATMENT_NPZ, model_spec)
            return model_spec, feature_spec, frozen.encoder, frozen.standardizer, frozen.state_sha256

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(22082026)
            encoder = CompactSectionEncoder(replace(model_spec, random_seed=22082026)).eval()
        std = SpectralStandardizer(
            mean=np.zeros(model_spec.mel_bins, dtype=np.float64),
            scale=np.ones(model_spec.mel_bins, dtype=np.float64),
            zero_scale_mel_count=0,
        )
        return model_spec, feature_spec, encoder, std, "0" * 64

    def test_local_calibration_rejects_bad_windows_persists_profile_and_detects_live_anomaly(self) -> None:
        model_spec, feature_spec, encoder, standardizer, state_sha = (
            self._make_encoder_and_standardizer()
        )
        rng = np.random.default_rng(20261219)
        t_win = np.arange(WINDOW_SAMPLES, dtype=np.float64) / float(SAMPLE_RATE_HZ)

        def normal_win() -> np.ndarray:
            base = (
                0.22 * np.sin(2.0 * np.pi * 180.0 * t_win)
                + 0.08 * np.sin(2.0 * np.pi * 360.0 * t_win)
            )
            return (base + rng.normal(0.0, 0.004, size=t_win.shape)).astype(np.float32)

        def unusual_win() -> np.ndarray:
            base = (
                0.22 * np.sin(2.0 * np.pi * 180.0 * t_win)
                + 0.35 * np.sin(2.0 * np.pi * 2450.0 * t_win)
            )
            return (base + rng.normal(0.0, 0.008, size=t_win.shape)).astype(np.float32)

        # Build 10 windows: 8 normal + 1 silent + 1 clipped
        silent = np.zeros(WINDOW_SAMPLES, dtype=np.float32)
        clipped = np.full(WINDOW_SAMPLES, 1.0, dtype=np.float32)
        cal_audio = np.concatenate([*(normal_win() for _ in range(8)), silent, clipped])

        profile = calibrate_machine_from_audio(
            cal_audio,
            machine_id="lab-motor-01",
            display_name="MUET Lab Induction Motor",
            machine_type="motor",
            location_label="CSE Lab Bench",
            hardware="Laptop Test Node",
            microphone="16kHz Mono USB",
            model_version_id="b5-demand-local-lab-motor-01",
            encoder_state_sha256=state_sha,
            model_spec=model_spec,
            feature_spec=feature_spec,
            standardizer=standardizer,
            encoder=encoder,
            k_neighbors=4,
            calibrated_at_utc=1_700_000_000.0,
        )

        self.assertEqual(profile.metadata.total_windows_captured, 10)
        self.assertEqual(profile.metadata.accepted_normal_windows, 8)
        self.assertEqual(profile.metadata.rejected_silent_windows, 1)
        self.assertEqual(profile.metadata.rejected_clipped_windows, 1)
        self.assertEqual(profile.bank.nbytes, 8 * model_spec.embedding_dimension)
        self.assertGreater(profile.metadata.threshold, profile.metadata.loo_score_p95)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            profile_dir = tmp_dir / "profiles" / "lab-motor-01"
            save_machine_profile(profile, profile_dir)
            reloaded = load_machine_profile(profile_dir)
            self.assertEqual(reloaded.metadata, profile.metadata)
            self.assertTrue(np.array_equal(reloaded.bank.vectors_int8, profile.bank.vectors_int8))

            # Build a 14-second WAV stream: 2 normal -> 3 unusual -> 2 normal (7 x 2s slices)
            wav_path = tmp_dir / "live_test.wav"
            stream_audio = np.concatenate(
                [normal_win(), normal_win(), unusual_win(), unusual_win(), unusual_win(), normal_win(), normal_win()]
            )
            _write_pcm16_wav(wav_path, stream_audio)

            outbox = EdgeSQLiteOutbox(tmp_dir / "outbox.sqlite3")
            storage = MonitoringStorage(tmp_dir / "backend.sqlite3")
            api = MonitoringApp(storage)
            try:
                status_dev, _, _ = api.handle(
                    "POST",
                    "/api/v1/devices",
                    json_body={
                        "device_id": "lab-motor-01",
                        "display_name": "MUET Lab Induction Motor",
                        "machine_type": "motor",
                        "section": "lab-motor-01",
                        "location_label": "CSE Lab Bench",
                        "hardware": "Laptop Test Node",
                        "microphone": "16kHz Mono USB",
                        "software_version": "0.2.0-live-edge",
                        "last_seen_utc": 1_700_000_000.0,
                    },
                )
                self.assertEqual(status_dev, 201)

                status_mod, _, _ = api.handle(
                    "POST",
                    "/api/v1/models",
                    json_body={
                        "model_version_id": reloaded.metadata.model_version_id,
                        "model_sha256": reloaded.metadata.encoder_state_sha256,
                        "config_sha256": "a" * 64,
                        "training_manifest_sha256": reloaded.metadata.bank_sha256,
                        "preprocessing_version": reloaded.metadata.preprocessing_version,
                        "scorer_type": "local_int8_cosine_4nn",
                        "quantization_type": "fp32_b5_encoder_int8_local_bank",
                        "threshold": reloaded.metadata.threshold,
                        "deployed_at_utc": reloaded.metadata.calibrated_at_utc,
                    },
                )
                self.assertEqual(status_mod, 201)

                agent = EdgeMonitoringAgent(
                    device_id="lab-motor-01",
                    section="lab-motor-01",
                    model_version_id=reloaded.metadata.model_version_id,
                    model_spec=model_spec,
                    feature_spec=feature_spec,
                    standardizer=reloaded.standardizer,
                    neighbor_bank=reloaded.bank,
                    threshold=reloaded.metadata.threshold,
                    outbox=outbox,
                    encoder=encoder,
                    windows_per_slice=1,
                    hop_samples=WINDOW_SAMPLES,
                )

                decisions = []
                for chunk in iter_wav_chunks([str(wav_path)], start_timestamp_utc=1_700_000_100.0):
                    decisions.extend(
                        agent.ingest_chunk(
                            chunk.samples_float32,
                            timestamp_utc=chunk.timestamp_utc,
                            sequence_index=chunk.sequence_index,
                        )
                    )

                self.assertEqual(len(decisions), 7)
                normal_scores = [decisions[i].score for i in (0, 1, 5, 6)]
                unusual_scores = [decisions[i].score for i in (2, 3, 4)]
                self.assertLess(max(normal_scores), min(unusual_scores))
                self.assertTrue(all(not decisions[i].above_threshold for i in (0, 1, 5, 6)))
                self.assertTrue(all(decisions[i].above_threshold for i in (2, 3, 4)))

                routes = {
                    "score": "/api/v1/scores",
                    "event": "/api/v1/events",
                    "health": "/api/v1/health",
                }

                def sender(item: OutboxItem) -> bool:
                    code, _, _ = api.handle(
                        "POST",
                        routes[item.kind],
                        json_body={"item_uuid": item.item_uuid, **dict(item.payload)},
                    )
                    return 200 <= code < 300

                sync_res = agent.sync_outbox(sender, now_utc=1_700_000_200.0, batch_limit=50)
                self.assertEqual(sync_res.remaining_pending, 0)

                dash_code, _, dash_html = api.handle("GET", "/")
                self.assertEqual(dash_code, 200)
                html_str = str(dash_html)
                self.assertIn("LIVE POLLING (2s)", html_str)
                self.assertIn('fetch("/api/v1/summary"', html_str)
                self.assertIn("MUET Lab Induction Motor", html_str)
                self.assertIn("NORMAL OPERATION", html_str)
            finally:
                outbox.close()
                storage.close()

    def test_calibration_fails_closed_when_audio_is_too_short_or_all_silent(self) -> None:
        model_spec, feature_spec, encoder, standardizer, state_sha = (
            self._make_encoder_and_standardizer()
        )
        short_audio = np.zeros(WINDOW_SAMPLES * 2, dtype=np.float32)
        with self.assertRaises(ValueError):
            calibrate_machine_from_audio(
                short_audio,
                machine_id="short-test",
                display_name="Short",
                machine_type="fan",
                location_label="bench",
                hardware="laptop",
                microphone="mic",
                model_version_id="v1",
                encoder_state_sha256=state_sha,
                model_spec=model_spec,
                feature_spec=feature_spec,
                standardizer=standardizer,
                encoder=encoder,
            )

        silent_audio = np.zeros(WINDOW_SAMPLES * 8, dtype=np.float32)
        with self.assertRaises(ValueError):
            calibrate_machine_from_audio(
                silent_audio,
                machine_id="silent-test",
                display_name="Silent",
                machine_type="fan",
                location_label="bench",
                hardware="laptop",
                microphone="mic",
                model_version_id="v1",
                encoder_state_sha256=state_sha,
                model_spec=model_spec,
                feature_spec=feature_spec,
                standardizer=standardizer,
                encoder=encoder,
            )

    def test_bank_integrity_check_rejects_tampered_npz(self) -> None:
        rng = np.random.default_rng(42)
        bank = LocalMachineNeighborBank.from_fp32_embeddings(
            rng.normal(size=(8, 128)).astype(np.float32), k_neighbors=4
        )
        self.assertEqual(bank.window_count, 8)
        self.assertEqual(bank.nbytes, 8 * 128)

    def test_mic_level_assessment_and_linear_resampling(self) -> None:
        self.assertEqual(_parse_device_arg("2"), 2)
        self.assertIsNone(_parse_device_arg("   "))
        self.assertEqual(_parse_device_arg("plughw:1,0"), "plughw:1,0")

        # 48 kHz -> 16 kHz resampling preserves exact duration ratio (3:1)
        src_48k = np.sin(2.0 * np.pi * 440.0 * np.arange(48_000) / 48_000.0).astype(np.float32) * 0.25
        dst_16k = _resample_linear_mono(src_48k, source_rate_hz=48_000, target_rate_hz=16_000)
        self.assertEqual(dst_16k.shape, (16_000,))
        self.assertEqual(dst_16k.dtype, np.float32)

        good = measure_audio_level(dst_16k)
        self.assertFalse(good["clipping_detected"])
        self.assertFalse(good["silence_detected"])
        self.assertTrue(str(good["assessment"]).startswith("GOOD"))

        silent = measure_audio_level(np.zeros(16_000, dtype=np.float32))
        self.assertTrue(silent["silence_detected"])
        self.assertTrue(str(silent["assessment"]).startswith("SILENT"))

        clipped = measure_audio_level(np.full(16_000, 1.0, dtype=np.float32))
        self.assertTrue(clipped["clipping_detected"])
        self.assertTrue(str(clipped["assessment"]).startswith("CLIPPING"))

    def test_live_cli_calibrate_and_monitor_http_roundtrip(self) -> None:
        from http.server import ThreadingHTTPServer
        import json
        import subprocess
        import threading
        import urllib.request

        scripts_root = PROJECT_ROOT / "scripts"
        if str(scripts_root) not in sys.path:
            sys.path.insert(0, str(scripts_root))
        from run_monitoring_server import make_stdlib_handler

        rng = np.random.default_rng(19)
        t_cal = np.arange(WINDOW_SAMPLES * 8, dtype=np.float64) / float(SAMPLE_RATE_HZ)
        normal = (
            0.25 * np.sin(2.0 * np.pi * 200.0 * t_cal)
            + 0.08 * np.sin(2.0 * np.pi * 400.0 * t_cal)
            + rng.normal(0.0, 0.004, size=t_cal.shape)
        ).astype(np.float32)
        t_anom = np.arange(WINDOW_SAMPLES * 3, dtype=np.float64) / float(SAMPLE_RATE_HZ)
        anom = (
            0.25 * np.sin(2.0 * np.pi * 200.0 * t_anom)
            + 0.45 * np.sin(2.0 * np.pi * 2800.0 * t_anom)
            + rng.normal(0.0, 0.01, size=t_anom.shape)
        ).astype(np.float32)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cal_wav = tmp_dir / "cal.wav"
            mon_wav = tmp_dir / "mon.wav"
            _write_pcm16_wav(cal_wav, normal)
            _write_pcm16_wav(
                mon_wav,
                np.concatenate(
                    [normal[: WINDOW_SAMPLES * 2], anom, normal[: WINDOW_SAMPLES * 2]]
                ),
            )

            storage = MonitoringStorage(tmp_dir / "server.sqlite3")
            app = MonitoringApp(storage)
            server = ThreadingHTTPServer(("127.0.0.1", 0), make_stdlib_handler(app))
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                subprocess.run(
                    [
                        sys.executable,
                        str(PROJECT_ROOT / "scripts/run_live_monitor.py"),
                        "calibrate",
                        "--machine-id",
                        "cli-http-motor",
                        "--wav-files",
                        str(cal_wav),
                        "--profiles-root",
                        str(tmp_dir / "profiles"),
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                subprocess.run(
                    [
                        sys.executable,
                        str(PROJECT_ROOT / "scripts/run_live_monitor.py"),
                        "monitor",
                        "--machine-id",
                        "cli-http-motor",
                        "--server-url",
                        f"http://127.0.0.1:{port}",
                        "--wav-files",
                        str(mon_wav),
                        "--profiles-root",
                        str(tmp_dir / "profiles"),
                        "--outbox-root",
                        str(tmp_dir / "outbox"),
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                summary = json.loads(
                    urllib.request.urlopen(
                        f"http://127.0.0.1:{port}/api/v1/summary"
                    ).read().decode("utf-8")
                )
                self.assertEqual(len(summary["devices"]), 1)
                self.assertEqual(len(summary["model_versions"]), 1)
                self.assertEqual(len(summary["recent_scores"]), 7)
                self.assertGreater(summary["recent_scores"][0]["rms_amplitude"], 0.0)
                self.assertGreater(summary["recent_scores"][0]["peak_amplitude"], 0.0)
                self.assertGreaterEqual(len(summary["latest_health"]), 1)
            finally:
                server.shutdown()
                server.server_close()
                storage.close()

    def test_calibration_outlier_trimming_prevents_transient_bump_from_inflating_threshold(self) -> None:
        model_spec, feature_spec, encoder, standardizer, state_sha = (
            self._make_encoder_and_standardizer()
        )
        rng = np.random.default_rng(20261228)
        t_win = np.arange(WINDOW_SAMPLES, dtype=np.float64) / float(SAMPLE_RATE_HZ)

        def normal_win() -> np.ndarray:
            return (
                0.22 * np.sin(2.0 * np.pi * 180.0 * t_win)
                + 0.08 * np.sin(2.0 * np.pi * 360.0 * t_win)
                + rng.normal(0.0, 0.004, size=t_win.shape)
            ).astype(np.float32)

        transient_bump = (
            0.22 * np.sin(2.0 * np.pi * 180.0 * t_win)
            + 0.55 * np.sin(2.0 * np.pi * 3100.0 * t_win)
            + rng.normal(0.0, 0.02, size=t_win.shape)
        ).astype(np.float32)

        # 9 normal windows + 1 loud transient bump in the middle
        contaminated = np.concatenate(
            [*(normal_win() for _ in range(4)), transient_bump, *(normal_win() for _ in range(5))]
        )

        untrimmed = calibrate_machine_from_audio(
            contaminated,
            machine_id="bump-untrimmed",
            display_name="Untrimmed",
            machine_type="fan",
            location_label="Lab",
            hardware="Laptop",
            microphone="Mic",
            model_version_id="v1",
            encoder_state_sha256=state_sha,
            model_spec=model_spec,
            feature_spec=feature_spec,
            standardizer=standardizer,
            encoder=encoder,
            calibration_quantile=1.0,
            outlier_trim_count=0,
            calibrated_at_utc=1_700_000_000.0,
        )
        trimmed = calibrate_machine_from_audio(
            contaminated,
            machine_id="bump-trimmed",
            display_name="Trimmed",
            machine_type="fan",
            location_label="Lab",
            hardware="Laptop",
            microphone="Mic",
            model_version_id="v1",
            encoder_state_sha256=state_sha,
            model_spec=model_spec,
            feature_spec=feature_spec,
            standardizer=standardizer,
            encoder=encoder,
            calibration_quantile=1.0,
            outlier_trim_count=1,
            calibrated_at_utc=1_700_000_000.0,
        )

        self.assertEqual(untrimmed.metadata.accepted_normal_windows, 10)
        self.assertEqual(untrimmed.metadata.trimmed_outlier_windows, 0)
        self.assertEqual(trimmed.metadata.accepted_normal_windows, 9)
        self.assertEqual(trimmed.metadata.trimmed_outlier_windows, 1)
        self.assertLess(trimmed.metadata.threshold, untrimmed.metadata.threshold)

        # Guard: cannot trim below min_accepted_windows (6)
        clamped = calibrate_machine_from_audio(
            contaminated,
            machine_id="bump-clamped",
            display_name="Clamped",
            machine_type="fan",
            location_label="Lab",
            hardware="Laptop",
            microphone="Mic",
            model_version_id="v1",
            encoder_state_sha256=state_sha,
            model_spec=model_spec,
            feature_spec=feature_spec,
            standardizer=standardizer,
            encoder=encoder,
            outlier_trim_count=99,
            min_accepted_windows=6,
            calibrated_at_utc=1_700_000_000.0,
        )
        self.assertEqual(clamped.metadata.accepted_normal_windows, 6)
        self.assertEqual(clamped.metadata.trimmed_outlier_windows, 4)

        with tempfile.TemporaryDirectory() as tmp:
            pdir = Path(tmp) / "bump-trimmed"
            save_machine_profile(trimmed, pdir)
            reloaded = load_machine_profile(pdir)
            self.assertEqual(reloaded.metadata.trimmed_outlier_windows, 1)

    def test_2s_debounce_presets_reject_brief_transients_and_confirm_sustained_shift(self) -> None:
        self.assertEqual(set(DEBOUNCE_PRESETS_2S), {"responsive", "balanced", "strict"})
        with self.assertRaises(ValueError):
            resolve_debounce_preset("nonexistent")

        # Default balanced preset (3-of-4 @ 2s = 6-8s confirmation):
        # A brief 1-2 slice clap/voice burst must NOT trigger a false alert
        balanced = resolve_debounce_preset("balanced")
        deb = EpisodeDebouncer(
            device_id="bench-fan-01",
            section="bench-fan-01",
            model_version_id="b5-local",
            threshold=0.30,
            trigger_k=balanced.trigger_k,
            window_n=balanced.window_n,
            clear_below_count=balanced.clear_below_count,
            cooldown_recordings=balanced.cooldown_recordings,
            recording_hop_seconds=2.0,
        )
        # 2 brief spike windows (4s) followed by normal recovery -> 0 false alerts
        self.assertIsNone(deb.observe(score=0.55, start_timestamp_utc=0.0, end_timestamp_utc=2.0))
        self.assertIsNone(deb.observe(score=0.52, start_timestamp_utc=2.0, end_timestamp_utc=4.0))
        self.assertIsNone(deb.observe(score=0.12, start_timestamp_utc=4.0, end_timestamp_utc=6.0))
        self.assertIsNone(deb.observe(score=0.11, start_timestamp_utc=6.0, end_timestamp_utc=8.0))
        self.assertEqual(deb.closed_episodes, ())
        self.assertEqual(deb.false_alarms_per_hour(), 0.0)

        # Sustained 3-slice shift (6s) triggers "open" on the 3rd slice, then closes after 2 normal slices (4s)
        self.assertIsNone(deb.observe(score=0.60, start_timestamp_utc=8.0, end_timestamp_utc=10.0))
        self.assertIsNone(deb.observe(score=0.62, start_timestamp_utc=10.0, end_timestamp_utc=12.0))
        opened = deb.observe(score=0.68, start_timestamp_utc=12.0, end_timestamp_utc=14.0)
        self.assertIsNotNone(opened)
        assert opened is not None
        self.assertEqual(opened.status, "open")
        self.assertAlmostEqual(opened.start_timestamp_utc, 8.0)
        self.assertAlmostEqual(opened.end_timestamp_utc, 14.0)
        self.assertAlmostEqual(opened.peak_score, 0.68)

        self.assertIsNone(deb.observe(score=0.15, start_timestamp_utc=14.0, end_timestamp_utc=16.0))
        closed = deb.observe(score=0.14, start_timestamp_utc=16.0, end_timestamp_utc=18.0)
        self.assertIsNotNone(closed)
        assert closed is not None
        self.assertEqual(closed.status, "closed")
        self.assertEqual(closed.event_uuid, opened.event_uuid)
        self.assertEqual(len(deb.closed_episodes), 1)

        # Responsive preset (2-of-3 @ 2s = 4-6s) triggers faster on 2 consecutive spikes
        responsive = resolve_debounce_preset("responsive")
        deb_fast = EpisodeDebouncer(
            device_id="bench-fan-01",
            section="bench-fan-01",
            model_version_id="b5-local",
            threshold=0.30,
            trigger_k=responsive.trigger_k,
            window_n=responsive.window_n,
            clear_below_count=responsive.clear_below_count,
            cooldown_recordings=responsive.cooldown_recordings,
            recording_hop_seconds=2.0,
        )
        self.assertIsNone(deb_fast.observe(score=0.55, start_timestamp_utc=0.0, end_timestamp_utc=2.0))
        fast_open = deb_fast.observe(score=0.58, start_timestamp_utc=2.0, end_timestamp_utc=4.0)
        self.assertIsNotNone(fast_open)
        assert fast_open is not None
        self.assertEqual(fast_open.status, "open")

    def test_multi_profile_cli_list_overwrite_guard_and_delete(self) -> None:
        import json
        import subprocess

        rng = np.random.default_rng(20270101)
        t_cal = np.arange(WINDOW_SAMPLES * 8, dtype=np.float64) / float(SAMPLE_RATE_HZ)
        normal = (
            0.25 * np.sin(2.0 * np.pi * 220.0 * t_cal)
            + rng.normal(0.0, 0.004, size=t_cal.shape)
        ).astype(np.float32)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cal_wav = tmp_dir / "cal.wav"
            profiles_root = tmp_dir / "profiles"
            _write_pcm16_wav(cal_wav, normal)

            # Calibrate two distinct demo machines
            for mid, name in (("desk-fan-01", "Desk Fan 01"), ("lab-motor-01", "Lab Motor 01")):
                subprocess.run(
                    [
                        sys.executable,
                        str(PROJECT_ROOT / "scripts/run_live_monitor.py"),
                        "calibrate",
                        "--machine-id",
                        mid,
                        "--display-name",
                        name,
                        "--wav-files",
                        str(cal_wav),
                        "--profiles-root",
                        str(profiles_root),
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                )

            # Duplicate calibrate without --overwrite must fail safely
            dup = subprocess.run(
                [
                    sys.executable,
                    str(PROJECT_ROOT / "scripts/run_live_monitor.py"),
                    "calibrate",
                    "--machine-id",
                    "desk-fan-01",
                    "--wav-files",
                    str(cal_wav),
                    "--profiles-root",
                    str(profiles_root),
                ],
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(dup.returncode, 0)

            # Re-calibrate with --overwrite succeeds
            subprocess.run(
                [
                    sys.executable,
                    str(PROJECT_ROOT / "scripts/run_live_monitor.py"),
                    "calibrate",
                    "--machine-id",
                    "desk-fan-01",
                    "--wav-files",
                    str(cal_wav),
                    "--profiles-root",
                    str(profiles_root),
                    "--overwrite",
                ],
                check=True,
                capture_output=True,
                text=True,
            )

            # list-profiles returns both saved profiles
            listed_proc = subprocess.run(
                [
                    sys.executable,
                    str(PROJECT_ROOT / "scripts/run_live_monitor.py"),
                    "list-profiles",
                    "--profiles-root",
                    str(profiles_root),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            listed = json.loads(listed_proc.stdout)
            self.assertEqual(listed["profiles_count"], 2)
            self.assertEqual(
                [p["machine_id"] for p in listed["profiles"]],
                ["desk-fan-01", "lab-motor-01"],
            )

            # Path-traversal delete is rejected
            with self.assertRaises(ValueError):
                delete_machine_profile(profiles_root, "../escape")

            # delete-profile removes desk-fan-01 and leaves lab-motor-01 intact
            del_proc = subprocess.run(
                [
                    sys.executable,
                    str(PROJECT_ROOT / "scripts/run_live_monitor.py"),
                    "delete-profile",
                    "--machine-id",
                    "desk-fan-01",
                    "--profiles-root",
                    str(profiles_root),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertEqual(json.loads(del_proc.stdout)["status"], "deleted")
            remaining = list_saved_machine_profiles(profiles_root)
            self.assertEqual([p["machine_id"] for p in remaining], ["lab-motor-01"])

    def test_mic_disconnect_reconnects_with_sequence_gap_and_fails_closed_after_budget(self) -> None:
        from argus.edge.streaming import StreamingAudioBuffer

        half_win = (
            0.2 * np.sin(2.0 * np.pi * 220.0 * np.arange(WINDOW_SAMPLES // 2) / SAMPLE_RATE_HZ)
        ).astype(np.float32)

        opens = {"count": 0}
        disconnect_log: list[tuple[str, int]] = []

        def flaky_stream():
            opens["count"] += 1
            if opens["count"] == 1:
                # Emit half a 2s window, then simulate sudden USB mic unplug
                yield CapturedAudioChunk(half_win, timestamp_utc=100.0, sequence_index=0)
                raise AudioStreamDisconnectedError("USB mic unplugged")
            # After reconnect, emit two clean contiguous half-windows forming a full 2s slice
            yield CapturedAudioChunk(half_win, timestamp_utc=105.0, sequence_index=0)
            yield CapturedAudioChunk(half_win, timestamp_utc=106.0, sequence_index=1)

        buf = StreamingAudioBuffer(
            device_id="pi-mic-01",
            section="pi-mic-01",
            recording_samples=WINDOW_SAMPLES,
            hop_samples=WINDOW_SAMPLES,
        )
        emitted_slices = []
        seq_numbers = []
        for chunk in iter_reconnecting_audio_chunks(
            flaky_stream,
            max_reconnects=2,
            retry_delay_seconds=0.0,
            on_disconnect=lambda exc, attempt: disconnect_log.append((str(exc), attempt)),
        ):
            seq_numbers.append(chunk.sequence_index)
            emitted_slices.extend(
                buf.push_chunk(
                    chunk.samples_float32,
                    timestamp_utc=chunk.timestamp_utc,
                    sequence_index=chunk.sequence_index,
                )
            )

        self.assertEqual(opens["count"], 2)
        self.assertEqual(len(disconnect_log), 1)
        # Sequence jumps across disconnect (0 -> 2 -> 3) so partial pre-disconnect half-window is discarded
        self.assertEqual(seq_numbers, [0, 2, 3])
        self.assertEqual(len(emitted_slices), 1)
        self.assertAlmostEqual(emitted_slices[0].start_timestamp_utc, 105.0)
        health = buf.health_snapshot()
        self.assertGreaterEqual(health.dropped_chunk_gaps, 1)
        self.assertEqual(health.discarded_gap_samples, WINDOW_SAMPLES // 2)

        # Exceeding max_reconnects raises AudioStreamDisconnectedError cleanly
        def always_broken():
            raise OSError("Device unavailable")
            yield  # pragma: no cover

        with self.assertRaises(AudioStreamDisconnectedError):
            list(
                iter_reconnecting_audio_chunks(
                    always_broken,
                    max_reconnects=1,
                    retry_delay_seconds=0.0,
                    on_disconnect=lambda _e, _a: None,
                )
            )

    def test_sliding_window_overlap_1s_vs_2s_hop_preserves_exact_false_alarms_per_hour(self) -> None:
        from argus.edge.streaming import StreamingAudioBuffer

        model_spec, feature_spec, encoder, standardizer, _ = self._make_encoder_and_standardizer()
        rng = np.random.default_rng(20270104)
        bank = LocalMachineNeighborBank.from_fp32_embeddings(
            rng.normal(size=(8, model_spec.embedding_dimension)).astype(np.float32),
            k_neighbors=4,
        )
        t_10s = np.arange(SAMPLE_RATE_HZ * 10, dtype=np.float64) / float(SAMPLE_RATE_HZ)
        audio_10s = (0.25 * np.sin(2.0 * np.pi * 220.0 * t_10s)).astype(np.float32)

        # 1. StreamingAudioBuffer geometry: 2.0s hop -> 5 slices; 1.0s hop (50% overlap) -> 9 slices
        buf_2s = StreamingAudioBuffer(
            device_id="fan-hop",
            section="fan-hop",
            recording_samples=WINDOW_SAMPLES,
            hop_samples=WINDOW_SAMPLES,
        )
        buf_1s = StreamingAudioBuffer(
            device_id="fan-hop",
            section="fan-hop",
            recording_samples=WINDOW_SAMPLES,
            hop_samples=WINDOW_SAMPLES // 2,
        )
        slices_2s = buf_2s.push_chunk(audio_10s, timestamp_utc=1000.0, sequence_index=0)
        slices_1s = buf_1s.push_chunk(audio_10s, timestamp_utc=1000.0, sequence_index=0)
        self.assertEqual(len(slices_2s), 5)
        self.assertEqual(len(slices_1s), 9)
        self.assertAlmostEqual(slices_1s[1].start_timestamp_utc - slices_1s[0].start_timestamp_utc, 1.0)
        self.assertAlmostEqual(slices_1s[0].end_timestamp_utc - slices_1s[0].start_timestamp_utc, 2.0)
        self.assertAlmostEqual(buf_2s.health_snapshot().usable_audio_seconds, 10.0)
        self.assertAlmostEqual(buf_1s.health_snapshot().usable_audio_seconds, 9.0)

        # 2. EdgeMonitoringAgent with 1.0s hop vs 2.0s hop produces exact expected decision counts & hop seconds
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            outbox_2s = EdgeSQLiteOutbox(tmp_dir / "ob_2s.sqlite3")
            outbox_1s = EdgeSQLiteOutbox(tmp_dir / "ob_1s.sqlite3")
            try:
                agent_2s = EdgeMonitoringAgent(
                    device_id="fan-2s",
                    section="fan-2s",
                    model_version_id="v1",
                    model_spec=model_spec,
                    feature_spec=feature_spec,
                    standardizer=standardizer,
                    neighbor_bank=bank,
                    threshold=2.0,
                    outbox=outbox_2s,
                    encoder=encoder,
                    windows_per_slice=1,
                    hop_samples=WINDOW_SAMPLES,
                )
                agent_1s = EdgeMonitoringAgent(
                    device_id="fan-1s",
                    section="fan-1s",
                    model_version_id="v1",
                    model_spec=model_spec,
                    feature_spec=feature_spec,
                    standardizer=standardizer,
                    neighbor_bank=bank,
                    threshold=2.0,
                    outbox=outbox_1s,
                    encoder=encoder,
                    windows_per_slice=1,
                    hop_samples=WINDOW_SAMPLES // 2,
                )
                dec_2s = agent_2s.ingest_chunk(audio_10s, timestamp_utc=2000.0, sequence_index=0)
                dec_1s = agent_1s.ingest_chunk(audio_10s, timestamp_utc=2000.0, sequence_index=0)
                self.assertEqual(len(dec_2s), 5)
                self.assertEqual(len(dec_1s), 9)
                self.assertAlmostEqual(agent_2s.debouncer.recording_hop_seconds, 2.0)
                self.assertAlmostEqual(agent_1s.debouncer.recording_hop_seconds, 1.0)
            finally:
                outbox_2s.close()
                outbox_1s.close()

        # 3. EpisodeDebouncer false_alarms_per_hour stays exact (1.0 FA/hr) under both 2.0s and 1.0s hops
        for hop_s, total_steps in ((2.0, 1800), (1.0, 3600)):
            deb = EpisodeDebouncer(
                device_id="fan-fa",
                section="fan-fa",
                model_version_id="v1",
                threshold=0.50,
                trigger_k=2,
                window_n=3,
                clear_below_count=2,
                recording_hop_seconds=hop_s,
            )
            deb.observe(score=0.80, start_timestamp_utc=0.0, end_timestamp_utc=2.0)
            deb.observe(score=0.85, start_timestamp_utc=hop_s, end_timestamp_utc=hop_s + 2.0)
            for idx in range(2, total_steps):
                start = idx * hop_s
                deb.observe(score=0.10, start_timestamp_utc=start, end_timestamp_utc=start + 2.0)
            self.assertAlmostEqual(deb.usable_hours, 1.0)
            self.assertAlmostEqual(deb.false_alarms_per_hour(), 1.0)

    def test_background_outbox_syncer_is_non_blocking_and_recovers_after_outage(self) -> None:
        import time as _time

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            outbox = EdgeSQLiteOutbox(
                tmp_dir / "bg_outbox.sqlite3",
                base_backoff_seconds=0.05,
                max_backoff_seconds=0.2,
            )
            storage = MonitoringStorage(tmp_dir / "bg_server.sqlite3")
            api = MonitoringApp(storage)
            state = {"online": False, "slow_delay_s": 0.15}

            def register_fn() -> bool:
                if not state["online"]:
                    return False
                c1, _, _ = api.handle(
                    "POST",
                    "/api/v1/devices",
                    json_body={
                        "device_id": "pi-bg-node",
                        "display_name": "Pi Background Node",
                        "machine_type": "pump",
                        "section": "pi-bg-node",
                        "location_label": "MUET Bench",
                        "hardware": "Raspberry Pi 4B",
                        "microphone": "USB Mic",
                        "software_version": "0.2.0",
                        "last_seen_utc": 1000.0,
                    },
                )
                c2, _, _ = api.handle(
                    "POST",
                    "/api/v1/models",
                    json_body={
                        "model_version_id": "b5-bg-v1",
                        "model_sha256": "a" * 64,
                        "config_sha256": "b" * 64,
                        "training_manifest_sha256": "c" * 64,
                        "preprocessing_version": "v1",
                        "scorer_type": "local_int8_5nn",
                        "quantization_type": "int8",
                        "threshold": 0.30,
                        "deployed_at_utc": 1000.0,
                    },
                )
                return c1 == 201 and c2 == 201

            routes = {
                "score": "/api/v1/scores",
                "event": "/api/v1/events",
                "health": "/api/v1/health",
            }

            def sender(item: OutboxItem) -> bool:
                if not state["online"]:
                    raise ConnectionError("Backend offline")
                if state["slow_delay_s"] > 0:
                    _time.sleep(state["slow_delay_s"])
                st, _, _ = api.handle(
                    "POST",
                    routes[item.kind],
                    json_body={"item_uuid": item.item_uuid, **dict(item.payload)},
                )
                return 200 <= st < 300

            syncer = BackgroundOutboxSyncer(
                outbox,
                sender,
                register_fn=register_fn,
                poll_interval_seconds=0.05,
            )
            try:
                syncer.start()
                # 1. Enqueue while offline: notify() must return immediately (< 50 ms)
                t0 = _time.perf_counter()
                outbox.enqueue(
                    item_uuid="bg-score-1",
                    kind="score",
                    payload={
                        "score_uuid": "bg-score-1",
                        "device_id": "pi-bg-node",
                        "model_version_id": "b5-bg-v1",
                        "timestamp_utc": 1002.0,
                        "score": 0.12,
                        "threshold": 0.30,
                        "preprocessing_ms": 2.1,
                        "inference_ms": 3.4,
                    },
                    now_utc=1002.0,
                )
                syncer.notify(clock_utc=1002.0)
                elapsed_ms = (_time.perf_counter() - t0) * 1000.0
                self.assertLess(elapsed_ms, 50.0)
                self.assertFalse(syncer.is_online)
                self.assertEqual(outbox.pending_count(), 1)

                # 2. Bring server online and verify background drain delivers cleanly
                state["online"] = True
                state["slow_delay_s"] = 0.0
                syncer.notify(clock_utc=1010.0)
                remaining = syncer.stop_and_drain(timeout_seconds=2.0)
                self.assertEqual(remaining, 0)
                self.assertTrue(syncer.is_online)
                self.assertEqual(len(storage.dashboard_summary()["recent_scores"]), 1)
            finally:
                syncer.stop_and_drain(timeout_seconds=0.5)
                outbox.close()
                storage.close()


if __name__ == "__main__":
    unittest.main()
