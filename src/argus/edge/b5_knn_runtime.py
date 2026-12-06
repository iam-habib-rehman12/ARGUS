"""Frozen B5 inference on one 10-second mono PCM WAV recording."""

from io import BytesIO
from statistics import mean
from time import perf_counter_ns
import wave

import numpy as np
import torch

from argus.audio.matched_reference_waveform_buffers import RECORDING_SAMPLES, RECORDING_WINDOWS, SAMPLE_RATE_HZ
from argus.features.logmel_cache import make_logmel_kernel
from argus.models.compact_cnn import SECTION_TO_CLASS
from argus.models.matched_reference_fit_runner import _features_for_parent


def decode_recording(wav_bytes):
    with wave.open(BytesIO(wav_bytes), "rb") as stream:
        if stream.getparams()[:5] != (1, 2, SAMPLE_RATE_HZ, RECORDING_SAMPLES, "NONE"):
            raise ValueError("Expected one 10-second mono 16 kHz PCM WAV")
        payload = stream.readframes(RECORDING_SAMPLES)
    if len(payload) != RECORDING_SAMPLES * 2:
        raise ValueError("Truncated WAV samples")
    return np.frombuffer(payload, dtype="<i2").astype(np.float32) / 32768


class B5KnnDetector:
    def __init__(self, state, model_spec, feature_spec, bank, threshold):
        if not np.isfinite(threshold) or state.encoder.training:
            raise ValueError("Expected a frozen B5 state and finite threshold")
        self.state = state
        self.model_spec = model_spec
        self.feature_spec = feature_spec
        self.kernel = make_logmel_kernel(feature_spec)
        self.bank = bank
        self.threshold = float(threshold)

    @torch.inference_mode()
    def score(self, wav_bytes, section):
        section_index = SECTION_TO_CLASS.get(section)
        if section_index is None:
            raise ValueError("A configured B5 pump section is required")
        start = perf_counter_ns()
        samples = decode_recording(wav_bytes)
        spec = self.model_spec
        features = np.empty((RECORDING_WINDOWS, spec.time_frames, spec.mel_bins), dtype=np.float32)
        _features_for_parent(samples, self.feature_spec, self.kernel, features)
        features = self.state.standardizer.transform(features, spec.time_frames, spec.mel_bins)
        ready = perf_counter_ns()
        _, embeddings = self.state.encoder(torch.from_numpy(features))
        encoded = perf_counter_ns()
        distances = self.bank.scores(embeddings.numpy(), np.full(RECORDING_WINDOWS, section_index))
        score = mean(distances.tolist())
        alarm = score >= self.threshold
        finish = perf_counter_ns()
        return score, alarm, {
            "preprocessing_ms": (ready - start) / 1e6,
            "encoder_ms": (encoded - ready) / 1e6,
            "scorer_ms": (finish - encoded) / 1e6,
            "end_to_end_ms": (finish - start) / 1e6,
        }
