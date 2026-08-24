"""Synthetic and governance tests for Day 8 waveform preprocessing."""

from __future__ import annotations

from array import array
from collections import Counter
import csv
from dataclasses import replace
import hashlib
from pathlib import Path
import sys
import tempfile
import unittest
import wave


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from argus.audio.waveform import (  # noqa: E402
    DecodedWaveform,
    calculate_window_bounds,
    create_window_manifest_rows,
    decode_verified_waveform,
    extract_window_samples,
    load_waveform_spec,
    select_smoke_recordings,
    serialize_window_manifest,
)
from argus.data.leakage import (  # noqa: E402
    STRICT_DG,
    RecordingIdentity,
    load_and_validate_recordings,
    load_leakage_spec,
    recording_index,
    validate_derivative_records,
)
from argus.data.manifest import sha256_file  # noqa: E402


CONFIG_PATH = (
    PROJECT_ROOT / "configs/preprocessing/mimii_due_pump_waveform_v1.toml"
)
LEAKAGE_CONFIG_PATH = (
    PROJECT_ROOT / "configs/leakage/mimii_due_pump_primary_v1.toml"
)


class WaveformTest(unittest.TestCase):
    """Verify sample-exact behavior without needing the raw research dataset."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.spec = load_waveform_spec(CONFIG_PATH, PROJECT_ROOT)
        cls.leakage_spec = load_leakage_spec(LEAKAGE_CONFIG_PATH, PROJECT_ROOT)
        cls.recording_rows, _, _ = load_and_validate_recordings(cls.leakage_spec)
        cls.recordings = recording_index(cls.recording_rows)

    def _wav_fixture(
        self,
        *,
        channels: int = 1,
        sample_rate: int = 16_000,
        sample_width: int = 2,
    ):
        temporary = tempfile.TemporaryDirectory()
        root = Path(temporary.name)
        path = root / "fixture.wav"
        pcm_values = [0, 16_384, -16_384, 32_767, -32_768, 1_000]
        if channels == 2:
            pcm_values = [value for sample in pcm_values for value in (sample, sample)]
        if sample_width == 2:
            pcm = array("h", pcm_values)
            if sys.byteorder == "big":
                pcm.byteswap()
            fragment = pcm.tobytes()
        elif sample_width == 1:
            fragment = bytes([128, 255, 0, 160, 96, 130] * channels)
        else:
            raise AssertionError("Unsupported test fixture width")
        with wave.open(str(path), "wb") as stream:
            stream.setnchannels(channels)
            stream.setsampwidth(sample_width)
            stream.setframerate(sample_rate)
            stream.writeframes(fragment)
        file_hash = sha256_file(path, 1024)
        frame_count = len(pcm_values) // channels
        recording = RecordingIdentity(
            file_id="fixture-recording",
            relative_path="fixture.wav",
            file_sha256=file_hash,
            section="00",
            domain="source",
            provided_partition="train",
            task_role="train",
            condition_label="normal",
            parent_recording_lineage="unknown",
            exact_duplicate_group_id="none",
            split_role="model_train_source_normal",
            access_class="fit",
        )
        audit = {
            "file_id": recording.file_id,
            "relative_path": recording.relative_path,
            "integrity_status": "verified",
            "decode_status": "ok",
            "observed_file_sha256": file_hash,
            "observed_file_size_bytes": str(path.stat().st_size),
            "frame_count": str(frame_count),
            "sample_rate_hz": str(sample_rate),
            "channel_count": str(channels),
        }
        fixture_spec = replace(self.spec, raw_root_path=root, hash_chunk_bytes=1024)
        return temporary, fixture_spec, recording, audit

    def test_reviewed_configuration_loads_without_third_party_dependency(self) -> None:
        self.assertEqual(self.spec.target_sample_rate_hz, 16_000)
        self.assertEqual(self.spec.expected_channels, 1)
        self.assertEqual(self.spec.expected_sample_width_bytes, 2)
        self.assertEqual(self.spec.window_samples, 32_000)
        self.assertEqual(self.spec.hop_samples, 32_000)
        self.assertEqual(self.spec.selection_role, "model_train_source_normal")

    def test_configuration_cannot_select_final_or_enable_features(self) -> None:
        source = CONFIG_PATH.read_text(encoding="utf-8")
        unsafe_role = source.replace(
            'split_role = "model_train_source_normal"',
            'split_role = "final_source_test"',
        )
        unsafe_features = source.replace(
            "extract_features = false", "extract_features = true"
        )
        unsafe_resampler = source.replace(
            'method = "none_require_exact_rate"',
            'method = "linear_interpolation"',
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name, payload, message in (
                ("role.toml", unsafe_role, "model-train source normal"),
                ("features.toml", unsafe_features, "scope violation"),
                ("resample.toml", unsafe_resampler, "resampling method"),
            ):
                with self.subTest(name=name):
                    path = root / name
                    path.write_text(payload, encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, message):
                        load_waveform_spec(path, PROJECT_ROOT)

    def test_pcm16_scaling_and_amplitude_flags_are_exact(self) -> None:
        temporary, spec, recording, audit = self._wav_fixture()
        try:
            waveform = decode_verified_waveform(spec, recording, audit)
            self.assertEqual(waveform.sample_rate_hz, 16_000)
            self.assertEqual(waveform.channel_count, 1)
            self.assertEqual(waveform.frame_count, 6)
            self.assertEqual(waveform.peak_absolute_pcm, 32_768)
            self.assertAlmostEqual(waveform.samples[1], 0.5, places=7)
            self.assertAlmostEqual(waveform.samples[2], -0.5, places=7)
            self.assertAlmostEqual(waveform.samples[3], 32_767 / 32_768, places=7)
            self.assertEqual(waveform.samples[4], -1.0)
            self.assertTrue(waveform.digital_endpoint_hit)
            self.assertTrue(waveform.near_full_scale_candidate)
            self.assertFalse(waveform.silent_candidate)
        finally:
            temporary.cleanup()

    def test_size_or_hash_drift_fails_before_acceptance(self) -> None:
        temporary, spec, recording, audit = self._wav_fixture()
        try:
            wrong_hash = replace(recording, file_sha256="0" * 64)
            wrong_audit = dict(audit, observed_file_sha256="0" * 64)
            with self.assertRaisesRegex(ValueError, "SHA-256 differs"):
                decode_verified_waveform(spec, wrong_hash, wrong_audit)

            wrong_size = dict(audit, observed_file_size_bytes="1")
            with self.assertRaisesRegex(ValueError, "size differs"):
                decode_verified_waveform(spec, recording, wrong_size)
        finally:
            temporary.cleanup()

    def test_stereo_unexpected_rate_and_width_fail_explicitly(self) -> None:
        cases = (
            ({"channels": 2}, "requires mono"),
            ({"sample_rate": 8_000}, "requires exact 16000 Hz"),
            ({"sample_width": 1}, "requires 16-bit"),
        )
        for parameters, message in cases:
            with self.subTest(parameters=parameters):
                temporary, spec, recording, audit = self._wav_fixture(**parameters)
                try:
                    with self.assertRaisesRegex(ValueError, message):
                        decode_verified_waveform(spec, recording, audit)
                finally:
                    temporary.cleanup()

    def test_fixed_window_bounds_drop_only_the_incomplete_tail(self) -> None:
        exact = calculate_window_bounds(160_000, 32_000, 32_000, "drop")
        self.assertEqual(len(exact), 5)
        self.assertEqual(
            [(bound.start_sample, bound.end_sample) for bound in exact],
            [
                (0, 32_000),
                (32_000, 64_000),
                (64_000, 96_000),
                (96_000, 128_000),
                (128_000, 160_000),
            ],
        )
        tail = calculate_window_bounds(160_123, 32_000, 32_000, "drop")
        self.assertEqual(tail, exact)
        with self.assertRaisesRegex(ValueError, "shorter than one"):
            calculate_window_bounds(31_999, 32_000, 32_000, "drop")
        with self.assertRaisesRegex(ValueError, "drop-tail"):
            calculate_window_bounds(160_000, 32_000, 32_000, "pad")

    def test_window_rows_are_deterministic_and_pass_day7_guard(self) -> None:
        parent = next(
            row
            for row in self.recording_rows
            if row.split_role == "model_train_source_normal"
        )
        waveform = DecodedWaveform(
            samples=array("f", [0.0]) * 64_000,
            sample_rate_hz=16_000,
            channel_count=1,
            sample_width_bytes=2,
            frame_count=64_000,
            peak_absolute_pcm=0,
            peak_fraction_full_scale=0.0,
            rms_fraction_full_scale=0.0,
            digital_endpoint_hit=False,
            near_full_scale_candidate=False,
            silent_candidate=True,
        )
        first = create_window_manifest_rows(self.spec, parent, waveform)
        second = create_window_manifest_rows(self.spec, parent, waveform)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 2)
        self.assertEqual(first[0]["inherited_split_role"], parent.split_role)
        self.assertNotEqual(first[0]["artifact_id"], first[1]["artifact_id"])
        guard = validate_derivative_records(
            self.leakage_spec,
            self.recordings,
            first,
            operation="development_cache_write",
            protocol_family=STRICT_DG,
        )
        self.assertEqual(guard["derivative_row_count"], 2)

        contaminated = dict(first[0], inherited_split_role="final_source_test")
        with self.assertRaisesRegex(ValueError, "does not inherit"):
            validate_derivative_records(
                self.leakage_spec,
                self.recordings,
                [contaminated],
                operation="development_cache_write",
                protocol_family=STRICT_DG,
            )

    def test_window_materialization_respects_exact_bounds(self) -> None:
        waveform = DecodedWaveform(
            samples=array("f", (float(index) for index in range(10))),
            sample_rate_hz=16_000,
            channel_count=1,
            sample_width_bytes=2,
            frame_count=10,
            peak_absolute_pcm=0,
            peak_fraction_full_scale=0.0,
            rms_fraction_full_scale=0.0,
            digital_endpoint_hit=False,
            near_full_scale_candidate=False,
            silent_candidate=False,
        )
        bounds = calculate_window_bounds(10, 4, 3, "drop")
        self.assertEqual(list(extract_window_samples(waveform, bounds[1])), [3.0, 4.0, 5.0, 6.0])

    def test_smoke_selection_is_two_source_normal_training_rows_per_section(self) -> None:
        with self.spec.split_csv_path.open(encoding="utf-8", newline="") as stream:
            assignment_rows = {
                row["file_id"]: row for row in csv.DictReader(stream)
            }
        selected = select_smoke_recordings(
            self.spec, self.recordings, assignment_rows
        )
        self.assertEqual(len(selected), 6)
        self.assertEqual(Counter(row.section for row in selected), Counter({"00": 2, "01": 2, "02": 2}))
        self.assertTrue(
            all(
                row.split_role == "model_train_source_normal"
                and row.domain == "source"
                and row.condition_label == "normal"
                for row in selected
            )
        )

    def test_window_manifest_serialization_is_deterministic(self) -> None:
        parent = next(iter(self.recordings.values()))
        waveform = DecodedWaveform(
            samples=array("f", [0.0]) * 32_000,
            sample_rate_hz=16_000,
            channel_count=1,
            sample_width_bytes=2,
            frame_count=32_000,
            peak_absolute_pcm=0,
            peak_fraction_full_scale=0.0,
            rms_fraction_full_scale=0.0,
            digital_endpoint_hit=False,
            near_full_scale_candidate=False,
            silent_candidate=True,
        )
        rows = create_window_manifest_rows(self.spec, parent, waveform)
        first = serialize_window_manifest(rows)
        second = serialize_window_manifest(rows)
        self.assertEqual(first, second)
        self.assertEqual(hashlib.sha256(first.encode()).hexdigest(), hashlib.sha256(second.encode()).hexdigest())


if __name__ == "__main__":
    unittest.main()
