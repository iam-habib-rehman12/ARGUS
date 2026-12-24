"""Streaming audio ring buffer, gap/quality detector, and episode debouncer (PSD §23.2, §26).

Provides the deterministic edge audio-to-event logic shared between prerecorded WAV
streams and live microphone capture (`sounddevice` / ALSA PCM16 chunks):

1. `StreamingAudioBuffer`:
   Ingests arbitrary-length mono 16 kHz PCM16 or float32 chunks with monotonic
   sequence numbers / timestamps, detects dropped chunks (`sequence_number` gaps),
   invalidates incomplete windows across stream gaps (never silently stitching stale
   audio across a drop!), and emits complete 10-second (`5 × 2.0 s`) recording slices
   with signal-quality telemetry (peak, RMS, clipping hit, silence flag).
2. `EpisodeDebouncer`:
   Converts consecutive recording-level anomaly scores into declared inspection
   episodes using a frozen `k_of_n` trigger window, `clear_below_count` hysteresis,
   and `cooldown_recordings` merge window. Computes PSD §23.2 `false_alarms_per_hour`
   over usable normal operating duration (counting episodes, never raw overlapping
   windows).
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
from typing import Any
import uuid

import numpy as np


DEFAULT_SAMPLE_RATE_HZ = 16_000
DEFAULT_WINDOW_SAMPLES = 32_000  # 2.0 s @ 16 kHz
DEFAULT_WINDOWS_PER_RECORDING = 5  # 10.0 s @ 16 kHz
DEFAULT_RECORDING_SAMPLES = DEFAULT_WINDOW_SAMPLES * DEFAULT_WINDOWS_PER_RECORDING
OPERATOR_RECOMMENDATION = (
    "The observed machine sound is unusual relative to learned normal behaviour; "
    "inspection is recommended."
)


@dataclass(frozen=True)
class DebouncePreset:
    """Named k-of-n debounce configuration tuned for 2-second live monitoring cadence."""

    name: str
    trigger_k: int
    window_n: int
    clear_below_count: int
    cooldown_recordings: int
    description: str


DEBOUNCE_PRESETS_2S: dict[str, DebouncePreset] = {
    "responsive": DebouncePreset(
        name="responsive",
        trigger_k=2,
        window_n=3,
        clear_below_count=2,
        cooldown_recordings=1,
        description="4-6s confirmation (2-of-3); fast response for quiet bench demos",
    ),
    "balanced": DebouncePreset(
        name="balanced",
        trigger_k=3,
        window_n=4,
        clear_below_count=2,
        cooldown_recordings=1,
        description="6-8s confirmation (3-of-4); rejects 1-2 window claps/voices while catching real shifts",
    ),
    "strict": DebouncePreset(
        name="strict",
        trigger_k=4,
        window_n=5,
        clear_below_count=3,
        cooldown_recordings=2,
        description="8-10s confirmation (4-of-5); low false-alarm mode for noisy rooms/workshops",
    ),
}


def resolve_debounce_preset(name: str) -> DebouncePreset:
    """Resolve a named 2-second debounce preset (`responsive`, `balanced`, `strict`)."""
    key = name.strip().lower()
    if key not in DEBOUNCE_PRESETS_2S:
        raise ValueError(
            f"Unknown debounce preset {name!r}; expected one of {sorted(DEBOUNCE_PRESETS_2S)}"
        )
    return DEBOUNCE_PRESETS_2S[key]


@dataclass(frozen=True)
class ReadyRecordingSlice:
    """One validated, contiguous 10-second audio slice ready for DSP + B5 scoring."""

    slice_id: str
    device_id: str
    section: str
    start_timestamp_utc: float
    end_timestamp_utc: float
    samples_float32: np.ndarray
    sample_rate_hz: int
    peak_amplitude: float
    rms_amplitude: float
    clipping_detected: bool
    silence_detected: bool


@dataclass(frozen=True)
class StreamHealthSnapshot:
    """Cumulative audio capture health telemetry for `HealthRecord` reporting."""

    chunks_ingested: int
    samples_ingested: int
    recordings_emitted: int
    dropped_chunk_gaps: int
    discarded_gap_samples: int
    clipped_recordings: int
    silent_recordings: int
    usable_audio_seconds: float


class StreamingAudioBuffer:
    """Deterministic 16 kHz mono ring buffer with strict gap invalidation.

    Whenever a `sequence_index` jump (`expected != observed`) is detected, any
    partially buffered samples prior to the gap are discarded and logged in
    `discarded_gap_samples` so an analysis window never spans a discontinuity.
    """

    def __init__(
        self,
        *,
        device_id: str,
        section: str,
        sample_rate_hz: int = DEFAULT_SAMPLE_RATE_HZ,
        recording_samples: int = DEFAULT_RECORDING_SAMPLES,
        hop_samples: int = DEFAULT_RECORDING_SAMPLES,
        clipping_threshold: float = 0.999,
        silence_rms_threshold: float = 1.0e-5,
    ) -> None:
        if not device_id.strip():
            raise ValueError("device_id must be non-empty")
        if not isinstance(section, str) or not section.strip():
            raise ValueError("section / machine profile label must be a non-empty string")
        if sample_rate_hz != DEFAULT_SAMPLE_RATE_HZ:
            raise ValueError("Frozen B5 frontend requires exact 16,000 Hz mono capture")
        if recording_samples <= 0 or hop_samples <= 0 or hop_samples > recording_samples:
            raise ValueError("Invalid recording_samples / hop_samples geometry")

        self.device_id = device_id.strip()
        self.section = section.strip()
        self.sample_rate_hz = sample_rate_hz
        self.recording_samples = recording_samples
        self.hop_samples = hop_samples
        self.clipping_threshold = float(clipping_threshold)
        self.silence_rms_threshold = float(silence_rms_threshold)

        self._buffer = np.empty(0, dtype=np.float32)
        self._buffer_start_ts: float | None = None
        self._expected_seq: int | None = None

        self._chunks_ingested = 0
        self._samples_ingested = 0
        self._recordings_emitted = 0
        self._dropped_chunk_gaps = 0
        self._discarded_gap_samples = 0
        self._clipped_recordings = 0
        self._silent_recordings = 0

    @staticmethod
    def pcm16_bytes_to_float32(pcm_bytes: bytes) -> np.ndarray:
        if len(pcm_bytes) % 2 != 0:
            raise ValueError("PCM16 byte payload length must be even")
        return np.frombuffer(pcm_bytes, dtype="<i2").astype(np.float32) / 32768.0

    def push_chunk(
        self,
        samples: np.ndarray | bytes,
        *,
        timestamp_utc: float,
        sequence_index: int | None = None,
    ) -> tuple[ReadyRecordingSlice, ...]:
        """Push one mono PCM16/float32 chunk and return zero or more complete 10 s slices."""
        if not np.isfinite(timestamp_utc):
            raise ValueError("timestamp_utc must be finite")

        if isinstance(samples, (bytes, bytearray, memoryview)):
            arr = self.pcm16_bytes_to_float32(bytes(samples))
        else:
            arr = np.asarray(samples, dtype=np.float32)
            if arr.ndim != 1:
                raise ValueError("StreamingAudioBuffer requires 1-D mono audio chunks")
        if not np.all(np.isfinite(arr)):
            raise ValueError("Audio chunk contains non-finite samples")
        if arr.size == 0:
            return ()

        # Detect dropped chunks via sequence number discontinuity
        if sequence_index is not None:
            if self._expected_seq is not None and sequence_index != self._expected_seq:
                if sequence_index < self._expected_seq:
                    raise ValueError("Out-of-order audio chunk sequence_index")
                self._dropped_chunk_gaps += int(sequence_index - self._expected_seq)
                self._discarded_gap_samples += int(self._buffer.size)
                self._buffer = np.empty(0, dtype=np.float32)
                self._buffer_start_ts = None
            self._expected_seq = sequence_index + 1

        if self._buffer.size == 0:
            self._buffer_start_ts = float(timestamp_utc)
            self._buffer = arr.copy()
        else:
            self._buffer = np.concatenate([self._buffer, arr], axis=0)

        self._chunks_ingested += 1
        self._samples_ingested += int(arr.size)

        emitted: list[ReadyRecordingSlice] = []
        while self._buffer.size >= self.recording_samples:
            assert self._buffer_start_ts is not None
            window = self._buffer[: self.recording_samples].copy()
            window.setflags(write=False)
            start_ts = self._buffer_start_ts
            duration_s = float(self.recording_samples) / float(self.sample_rate_hz)
            end_ts = start_ts + duration_s

            peak = float(np.max(np.abs(window)))
            rms = float(np.sqrt(np.mean(np.square(window, dtype=np.float64))))
            clipped = peak >= self.clipping_threshold
            silent = rms <= self.silence_rms_threshold
            if clipped:
                self._clipped_recordings += 1
            if silent:
                self._silent_recordings += 1

            self._recordings_emitted += 1
            slice_id = f"{self.device_id}-slice-{self._recordings_emitted:06d}"
            emitted.append(
                ReadyRecordingSlice(
                    slice_id=slice_id,
                    device_id=self.device_id,
                    section=self.section,
                    start_timestamp_utc=start_ts,
                    end_timestamp_utc=end_ts,
                    samples_float32=window,
                    sample_rate_hz=self.sample_rate_hz,
                    peak_amplitude=peak,
                    rms_amplitude=rms,
                    clipping_detected=clipped,
                    silence_detected=silent,
                )
            )
            self._buffer = self._buffer[self.hop_samples :]
            self._buffer_start_ts = start_ts + (
                float(self.hop_samples) / float(self.sample_rate_hz)
            )
            if self._buffer.size == 0:
                self._buffer_start_ts = None

        return tuple(emitted)

    def health_snapshot(self) -> StreamHealthSnapshot:
        usable_s = (
            float(self._recordings_emitted * self.hop_samples) / float(self.sample_rate_hz)
        )
        return StreamHealthSnapshot(
            chunks_ingested=self._chunks_ingested,
            samples_ingested=self._samples_ingested,
            recordings_emitted=self._recordings_emitted,
            dropped_chunk_gaps=self._dropped_chunk_gaps,
            discarded_gap_samples=self._discarded_gap_samples,
            clipped_recordings=self._clipped_recordings,
            silent_recordings=self._silent_recordings,
            usable_audio_seconds=usable_s,
        )


@dataclass(frozen=True)
class AnomalyEpisodeEvent:
    """One debounced anomaly episode suitable for local outbox persistence & FastAPI upload."""

    event_uuid: str
    device_id: str
    section: str
    model_version_id: str
    start_timestamp_utc: float
    end_timestamp_utc: float
    peak_score: float
    threshold: float
    trigger_k: int
    window_n: int
    above_threshold_count: int
    status: str
    message: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class EpisodeDebouncer:
    """Frozen `k`-of-`n` episode alert debouncer and false-alarms-per-hour tracker (PSD §23.2).

    - Opens an active episode when at least `trigger_k` of the last `window_n`
      valid (non-silent) recording scores satisfy `score >= threshold`, unless
      within `cooldown_recordings` of the previous closed episode (in which case
      the episode is merged/extended).
    - Closes an active episode after `clear_below_count` consecutive below-threshold
      recordings (or on `flush()`).
    - Generates deterministic UUIDv5 `event_uuid` keys from `(device_id, model_version_id,
      start_timestamp_utc)` so retries across network outages are strictly idempotent.
    """

    _NAMESPACE = uuid.UUID("7f9d3a10-6e2b-4c4e-9b1c-8a5c2f1e0d42")

    def __init__(
        self,
        *,
        device_id: str,
        section: str,
        model_version_id: str,
        threshold: float,
        trigger_k: int = 2,
        window_n: int = 3,
        clear_below_count: int = 2,
        cooldown_recordings: int = 1,
        recording_hop_seconds: float = 10.0,
    ) -> None:
        if not np.isfinite(threshold):
            raise ValueError("Threshold must be finite")
        if not (1 <= trigger_k <= window_n):
            raise ValueError("Require 1 <= trigger_k <= window_n")
        if clear_below_count < 1 or cooldown_recordings < 0 or recording_hop_seconds <= 0:
            raise ValueError("Invalid debounce hysteresis or hop parameters")

        self.device_id = device_id
        self.section = section
        self.model_version_id = model_version_id
        self.threshold = float(threshold)
        self.trigger_k = int(trigger_k)
        self.window_n = int(window_n)
        self.clear_below_count = int(clear_below_count)
        self.cooldown_recordings = int(cooldown_recordings)
        self.recording_hop_seconds = float(recording_hop_seconds)

        self._recent_flags: deque[bool] = deque(maxlen=self.window_n)
        self._recent_starts: deque[float] = deque(maxlen=self.window_n)
        self._recent_scores: deque[float] = deque(maxlen=self.window_n)

        self._active_start_ts: float | None = None
        self._active_end_ts: float | None = None
        self._active_peak_score: float = -np.inf
        self._active_above_count: int = 0
        self._consecutive_below: int = 0
        self._recordings_since_close: int | None = None

        self._usable_recordings: int = 0
        self._closed_episodes: list[AnomalyEpisodeEvent] = []

    def _make_uuid(self, start_ts: float) -> str:
        key = f"{self.device_id}:{self.section}:{self.model_version_id}:{start_ts:.6f}"
        return str(uuid.uuid5(self._NAMESPACE, key))

    def _build_event(self, status: str) -> AnomalyEpisodeEvent:
        assert self._active_start_ts is not None and self._active_end_ts is not None
        return AnomalyEpisodeEvent(
            event_uuid=self._make_uuid(self._active_start_ts),
            device_id=self.device_id,
            section=self.section,
            model_version_id=self.model_version_id,
            start_timestamp_utc=self._active_start_ts,
            end_timestamp_utc=self._active_end_ts,
            peak_score=float(self._active_peak_score),
            threshold=self.threshold,
            trigger_k=self.trigger_k,
            window_n=self.window_n,
            above_threshold_count=self._active_above_count,
            status=status,
            message=OPERATOR_RECOMMENDATION,
        )

    def observe(
        self,
        *,
        score: float,
        start_timestamp_utc: float,
        end_timestamp_utc: float,
        excluded_quality: bool = False,
    ) -> AnomalyEpisodeEvent | None:
        """Process one recording score; emit an `AnomalyEpisodeEvent` when triggered or closed."""
        if not np.isfinite(score):
            raise ValueError("Observed anomaly score must be finite")
        if end_timestamp_utc < start_timestamp_utc:
            raise ValueError("end_timestamp_utc cannot precede start_timestamp_utc")
        if excluded_quality:
            return None

        self._usable_recordings += 1
        above = float(score) >= self.threshold
        self._recent_flags.append(above)
        self._recent_starts.append(float(start_timestamp_utc))
        self._recent_scores.append(float(score))

        if self._recordings_since_close is not None:
            self._recordings_since_close += 1

        if self._active_start_ts is not None:
            if above:
                self._active_end_ts = float(end_timestamp_utc)
                self._active_peak_score = max(self._active_peak_score, float(score))
                self._active_above_count += 1
                self._consecutive_below = 0
                return self._build_event("active")

            self._consecutive_below += 1
            if self._consecutive_below >= self.clear_below_count:
                closed = self._build_event("closed")
                self._closed_episodes.append(closed)
                self._active_start_ts = None
                self._active_end_ts = None
                self._active_peak_score = -np.inf
                self._active_above_count = 0
                self._consecutive_below = 0
                self._recordings_since_close = 0
                self._recent_flags.clear()
                self._recent_starts.clear()
                self._recent_scores.clear()
                return closed
            return None

        # Not currently in an active episode: check k-of-n trigger
        if sum(self._recent_flags) >= self.trigger_k:
            # Merge into previous episode if within cooldown window
            if (
                self._closed_episodes
                and self._recordings_since_close is not None
                and self._recordings_since_close <= self.cooldown_recordings
            ):
                prev = self._closed_episodes.pop()
                self._active_start_ts = prev.start_timestamp_utc
                self._active_end_ts = float(end_timestamp_utc)
                self._active_peak_score = max(prev.peak_score, float(score))
                self._active_above_count = prev.above_threshold_count + (1 if above else 0)
            else:
                first_above_idx = next(
                    i for i, flag in enumerate(self._recent_flags) if flag
                )
                self._active_start_ts = float(self._recent_starts[first_above_idx])
                self._active_end_ts = float(end_timestamp_utc)
                self._active_peak_score = float(
                    max(
                        s
                        for s, f in zip(self._recent_scores, self._recent_flags)
                        if f
                    )
                )
                self._active_above_count = int(sum(self._recent_flags))
            self._consecutive_below = 0
            self._recordings_since_close = None
            return self._build_event("open")

        return None

    def flush(self) -> AnomalyEpisodeEvent | None:
        """Close and return any in-progress episode at end-of-session."""
        if self._active_start_ts is None:
            return None
        closed = self._build_event("closed")
        self._closed_episodes.append(closed)
        self._active_start_ts = None
        self._active_end_ts = None
        self._active_peak_score = -np.inf
        self._active_above_count = 0
        self._consecutive_below = 0
        return closed

    @property
    def closed_episodes(self) -> tuple[AnomalyEpisodeEvent, ...]:
        return tuple(self._closed_episodes)

    @property
    def usable_hours(self) -> float:
        return (self._usable_recordings * self.recording_hop_seconds) / 3600.0

    def false_alarms_per_hour(self) -> float:
        """Compute PSD §23.2 episode false-alarm rate over usable normal operating hours."""
        hours = self.usable_hours
        if hours <= 0.0:
            raise ValueError("Cannot compute false_alarms_per_hour with zero usable duration")
        total_episodes = len(self._closed_episodes) + (
            1 if self._active_start_ts is not None else 0
        )
        return float(total_episodes) / hours
