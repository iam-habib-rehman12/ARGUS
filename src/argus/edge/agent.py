"""End-to-end edge monitoring agent orchestrating audio stream -> B5+Cosine5NN -> debounce -> SQLite outbox -> HTTP sync (PSD §26).

Connects all implemented edge components into a single, testable, crash-resilient
pipeline that executes identically on a laptop (prerecorded WAV replay or live
microphone) and on a low-cost Linux ARM SBC (Raspberry Pi 4 / Zero 2 W):

    [PCM16/Float32 Chunks]
           │
           ▼
    [StreamingAudioBuffer]   (16 kHz mono, 10 s slices, sequence-gap invalidation)
           │
           ▼
    [Frozen Log-Mel + Norm]  (5 × 198 × 64 HTK log-mel, exact training parity)
           │
           ▼
    [Encoder + Cosine 5-NN]  (PyTorch FP32, ONNX FP32, or Static INT8 + INT8 Bank)
           │
           ▼
    [EpisodeDebouncer]       (k-of-n trigger, clear_below hysteresis, cooldown merge)
           │
           ▼
    [EdgeSQLiteOutbox]       (WAL persistence, bounded capacity, exponential backoff)
           │
           ▼
    [MonitoringApp / API]    (async batch sync whenever network/backend is reachable)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Callable, Sequence
import uuid
import wave

import numpy as np
import torch

from argus.audio.matched_reference_waveform_buffers import (
    RECORDING_SAMPLES,
    RECORDING_WINDOWS,
    SAMPLE_RATE_HZ,
    WINDOW_SAMPLES,
)
from argus.edge.onnx_int8_deployment import QuantizedNormalNeighborBank
from argus.edge.outbox import EdgeSQLiteOutbox, OutboxItem, SyncBatchResult
from argus.edge.streaming import (
    AnomalyEpisodeEvent,
    EpisodeDebouncer,
    ReadyRecordingSlice,
    StreamingAudioBuffer,
)
from argus.evaluation.final_evaluation_kernel import SectionNeighborScorer
from argus.features.logmel import FeatureSpec
from argus.features.logmel_cache import extract_logmel_matrix, make_logmel_kernel
from argus.models.b5_cosine_knn import NormalNeighborBank
from argus.models.compact_cnn import (
    SECTION_TO_CLASS,
    CompactCnnSpec,
    SpectralStandardizer,
)


@dataclass(frozen=True)
class EdgeSliceDecision:
    """Result of scoring one contiguous audio slice on the edge node."""

    slice_id: str
    device_id: str
    section: str
    start_timestamp_utc: float
    end_timestamp_utc: float
    score: float
    threshold: float
    above_threshold: bool
    excluded_quality: bool
    preprocessing_ms: float
    inference_ms: float
    emitted_event: AnomalyEpisodeEvent | None
    peak_amplitude: float = 0.0
    rms_amplitude: float = 0.0
    clipping_detected: bool = False
    silence_detected: bool = False


@dataclass(frozen=True)
class EdgeStreamRunSummary:
    """Aggregate telemetry produced after running an edge stream or WAV replay."""

    device_id: str
    section: str
    model_version_id: str
    slices_scored: int
    slices_above_threshold: int
    slices_excluded_quality: int
    dropped_chunk_gaps: int
    discarded_gap_samples: int
    closed_episodes: tuple[AnomalyEpisodeEvent, ...]
    usable_hours: float
    false_alarms_per_hour: float | None
    mean_preprocessing_ms: float
    mean_inference_ms: float
    pending_outbox_items: int


class EdgeMonitoringAgent:
    """Stateful, offline-resilient edge acoustic monitoring pipeline."""

    _SCORE_NS = uuid.UUID("3d6f8c21-9b4a-4e11-a23d-5c7e9f0b1a23")
    _HEALTH_NS = uuid.UUID("9a1b2c3d-4e5f-4a6b-8c7d-9e0f1a2b3c4d")

    def __init__(
        self,
        *,
        device_id: str,
        section: str,
        model_version_id: str,
        model_spec: CompactCnnSpec,
        feature_spec: FeatureSpec,
        standardizer: SpectralStandardizer,
        neighbor_bank: NormalNeighborBank | QuantizedNormalNeighborBank | SectionNeighborScorer | object,
        threshold: float,
        outbox: EdgeSQLiteOutbox,
        encoder: torch.nn.Module | None = None,
        embed_fn: Callable[[np.ndarray, int], np.ndarray] | None = None,
        trigger_k: int = 2,
        window_n: int = 3,
        clear_below_count: int = 2,
        cooldown_recordings: int = 1,
        windows_per_slice: int = RECORDING_WINDOWS,
        hop_samples: int | None = None,
    ) -> None:
        if not isinstance(section, str) or not section.strip():
            raise ValueError("section / machine profile label must be a non-empty string")
        if (encoder is None) == (embed_fn is None):
            raise ValueError("Provide exactly one of `encoder` or `embed_fn`")
        if windows_per_slice < 1:
            raise ValueError("windows_per_slice must be >= 1")

        slice_samples = int(windows_per_slice) * WINDOW_SAMPLES
        resolved_hop = slice_samples if hop_samples is None else int(hop_samples)

        self.device_id = device_id.strip()
        self.section = section.strip()
        self.section_index = SECTION_TO_CLASS.get(self.section, 0)
        self.windows_per_slice = int(windows_per_slice)
        self.model_version_id = model_version_id.strip()
        self.model_spec = model_spec
        self.feature_spec = feature_spec
        self.standardizer = standardizer
        self.neighbor_bank = neighbor_bank
        self.threshold = float(threshold)
        self.outbox = outbox
        self.encoder = encoder.eval() if encoder is not None else None
        self.embed_fn = embed_fn
        self.kernel = make_logmel_kernel(feature_spec)

        self.buffer = StreamingAudioBuffer(
            device_id=self.device_id,
            section=self.section,
            sample_rate_hz=SAMPLE_RATE_HZ,
            recording_samples=slice_samples,
            hop_samples=resolved_hop,
        )
        self.debouncer = EpisodeDebouncer(
            device_id=self.device_id,
            section=self.section,
            model_version_id=self.model_version_id,
            threshold=self.threshold,
            trigger_k=trigger_k,
            window_n=window_n,
            clear_below_count=clear_below_count,
            cooldown_recordings=cooldown_recordings,
            recording_hop_seconds=float(resolved_hop) / float(SAMPLE_RATE_HZ),
        )

        self._slices_scored = 0
        self._slices_above = 0
        self._slices_excluded = 0
        self._prep_ms_history: list[float] = []
        self._inf_ms_history: list[float] = []

    def _compute_embeddings(self, standardized: np.ndarray) -> np.ndarray:
        if self.embed_fn is not None:
            return np.asarray(
                self.embed_fn(standardized, self.windows_per_slice), dtype=np.float64
            )
        assert self.encoder is not None
        with torch.no_grad():
            out = self.encoder(torch.from_numpy(standardized))
            emb = out[1] if isinstance(out, tuple) else out
            return emb.detach().cpu().numpy().astype(np.float64)

    def _score_slice(self, audio_slice: ReadyRecordingSlice) -> EdgeSliceDecision:
        t0 = time.perf_counter_ns()
        spec = self.model_spec
        features = np.empty(
            (self.windows_per_slice, spec.time_frames, spec.mel_bins), dtype=np.float32
        )
        for win_idx in range(self.windows_per_slice):
            start = win_idx * WINDOW_SAMPLES
            features[win_idx] = extract_logmel_matrix(
                audio_slice.samples_float32[start : start + WINDOW_SAMPLES],
                self.feature_spec,
                self.kernel,
            )
        standardized = self.standardizer.transform(
            features, spec.time_frames, spec.mel_bins
        )
        t1 = time.perf_counter_ns()

        embeddings = self._compute_embeddings(standardized)
        section_vec = np.full(self.windows_per_slice, self.section_index, dtype=np.int64)
        window_scores = np.asarray(
            self.neighbor_bank.scores(embeddings, section_vec), dtype=np.float64
        )
        score = float(np.mean(window_scores))
        t2 = time.perf_counter_ns()

        prep_ms = (t1 - t0) / 1.0e6
        inf_ms = (t2 - t1) / 1.0e6
        excluded = bool(audio_slice.silence_detected)

        self._slices_scored += 1
        if excluded:
            self._slices_excluded += 1
        elif score >= self.threshold:
            self._slices_above += 1
        self._prep_ms_history.append(prep_ms)
        self._inf_ms_history.append(inf_ms)

        event = self.debouncer.observe(
            score=score,
            start_timestamp_utc=audio_slice.start_timestamp_utc,
            end_timestamp_utc=audio_slice.end_timestamp_utc,
            excluded_quality=excluded,
        )

        score_uuid = str(
            uuid.uuid5(
                self._SCORE_NS,
                f"{self.device_id}:{self.model_version_id}:{audio_slice.end_timestamp_utc:.6f}",
            )
        )
        self.outbox.enqueue(
            item_uuid=score_uuid,
            kind="score",
            payload={
                "score_uuid": score_uuid,
                "device_id": self.device_id,
                "model_version_id": self.model_version_id,
                "timestamp_utc": audio_slice.end_timestamp_utc,
                "score": score,
                "threshold": self.threshold,
                "preprocessing_ms": prep_ms,
                "inference_ms": inf_ms,
                "peak_amplitude": audio_slice.peak_amplitude,
                "rms_amplitude": audio_slice.rms_amplitude,
                "clipping_detected": audio_slice.clipping_detected,
                "silence_detected": audio_slice.silence_detected,
            },
            now_utc=audio_slice.end_timestamp_utc,
        )

        if event is not None:
            self.outbox.enqueue(
                item_uuid=event.event_uuid,
                kind="event",
                payload=event.to_dict(),
                now_utc=audio_slice.end_timestamp_utc,
            )

        return EdgeSliceDecision(
            slice_id=audio_slice.slice_id,
            device_id=self.device_id,
            section=self.section,
            start_timestamp_utc=audio_slice.start_timestamp_utc,
            end_timestamp_utc=audio_slice.end_timestamp_utc,
            score=score,
            threshold=self.threshold,
            above_threshold=(score >= self.threshold) and not excluded,
            excluded_quality=excluded,
            preprocessing_ms=prep_ms,
            inference_ms=inf_ms,
            emitted_event=event,
            peak_amplitude=audio_slice.peak_amplitude,
            rms_amplitude=audio_slice.rms_amplitude,
            clipping_detected=audio_slice.clipping_detected,
            silence_detected=audio_slice.silence_detected,
        )

    def ingest_chunk(
        self,
        samples: np.ndarray | bytes,
        *,
        timestamp_utc: float,
        sequence_index: int | None = None,
    ) -> list[EdgeSliceDecision]:
        """Feed one raw audio chunk into the ring buffer and score any completed 10 s slices."""
        ready_slices = self.buffer.push_chunk(
            samples, timestamp_utc=timestamp_utc, sequence_index=sequence_index
        )
        return [self._score_slice(sl) for sl in ready_slices]

    def record_health(
        self,
        *,
        timestamp_utc: float,
        cpu_percent: float = 0.0,
        ram_mb: float = 0.0,
        storage_free_mb: float = 0.0,
        inference_errors: int = 0,
        connectivity_status: str = "online",
    ) -> str:
        """Enqueue a `HealthRecord` combining stream drop metrics and system resource telemetry."""
        stream_health = self.buffer.health_snapshot()
        health_uuid = str(
            uuid.uuid5(self._HEALTH_NS, f"{self.device_id}:{timestamp_utc:.6f}")
        )
        self.outbox.enqueue(
            item_uuid=health_uuid,
            kind="health",
            payload={
                "health_uuid": health_uuid,
                "device_id": self.device_id,
                "timestamp_utc": float(timestamp_utc),
                "cpu_percent": float(cpu_percent),
                "ram_mb": float(ram_mb),
                "storage_free_mb": float(storage_free_mb),
                "dropped_windows": int(stream_health.dropped_chunk_gaps),
                "pending_outbox_items": int(self.outbox.pending_count()),
                "inference_errors": int(inference_errors),
                "connectivity_status": connectivity_status,
            },
            now_utc=timestamp_utc,
        )
        return health_uuid

    def sync_outbox(
        self,
        sender: Callable[[OutboxItem], bool],
        *,
        now_utc: float,
        batch_limit: int = 50,
    ) -> SyncBatchResult:
        """Flush queued scores, events, and health records to the backend API."""
        return self.outbox.sync_once(sender, now_utc=now_utc, batch_limit=batch_limit)

    def stream_wav_files(
        self,
        wav_paths: Sequence[Path],
        *,
        start_timestamp_utc: float = 1_700_000_000.0,
        chunk_samples: int = 16_000,
        sender: Callable[[OutboxItem], bool] | None = None,
    ) -> EdgeStreamRunSummary:
        """Replay a sequence of mono 16 kHz PCM16 WAV files as a continuous chunked stream."""
        cursor_ts = float(start_timestamp_utc)
        seq = 0
        for wav_path in wav_paths:
            with wave.open(str(wav_path), "rb") as stream:
                channels, sampwidth, rate, nframes, comptype, _ = stream.getparams()
                if (channels, sampwidth, rate, comptype) != (1, 2, SAMPLE_RATE_HZ, "NONE"):
                    raise ValueError(
                        f"WAV file {wav_path.name} must be mono 16 kHz PCM16; got {(channels, sampwidth, rate, comptype)}"
                    )
                remaining = nframes
                while remaining > 0:
                    to_read = min(chunk_samples, remaining)
                    raw_bytes = stream.readframes(to_read)
                    actual_samples = len(raw_bytes) // 2
                    self.ingest_chunk(
                        raw_bytes,
                        timestamp_utc=cursor_ts,
                        sequence_index=seq,
                    )
                    seq += 1
                    cursor_ts += float(actual_samples) / float(SAMPLE_RATE_HZ)
                    remaining -= actual_samples

        final_event = self.debouncer.flush()
        if final_event is not None:
            self.outbox.enqueue(
                item_uuid=final_event.event_uuid,
                kind="event",
                payload=final_event.to_dict(),
                now_utc=cursor_ts,
            )

        self.record_health(
            timestamp_utc=cursor_ts,
            connectivity_status="online" if sender is not None else "offline_buffered",
        )
        if sender is not None:
            while self.outbox.pending_count() > 0:
                res = self.sync_outbox(sender, now_utc=cursor_ts, batch_limit=100)
                if res.delivered == 0:
                    break

        health = self.buffer.health_snapshot()
        fa_hr = (
            self.debouncer.false_alarms_per_hour()
            if self.debouncer.usable_hours > 0.0
            else None
        )
        return EdgeStreamRunSummary(
            device_id=self.device_id,
            section=self.section,
            model_version_id=self.model_version_id,
            slices_scored=self._slices_scored,
            slices_above_threshold=self._slices_above,
            slices_excluded_quality=self._slices_excluded,
            dropped_chunk_gaps=health.dropped_chunk_gaps,
            discarded_gap_samples=health.discarded_gap_samples,
            closed_episodes=self.debouncer.closed_episodes,
            usable_hours=self.debouncer.usable_hours,
            false_alarms_per_hour=fa_hr,
            mean_preprocessing_ms=float(np.mean(self._prep_ms_history)) if self._prep_ms_history else 0.0,
            mean_inference_ms=float(np.mean(self._inf_ms_history)) if self._inf_ms_history else 0.0,
            pending_outbox_items=self.outbox.pending_count(),
        )
