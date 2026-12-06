from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from argus.edge.b5_knn_runtime import B5KnnDetector, decode_recording
from argus.features.logmel import load_feature_spec
from argus.models.b5_cosine_knn import NormalNeighborBank
from argus.models.compact_cnn import CompactSectionEncoder, SpectralStandardizer, load_compact_cnn_spec
from argus.models.matched_reference_augmentation import _wav_bytes


def test_runtime_decodes_scores_and_applies_the_frozen_threshold():
    root = Path(__file__).resolve().parents[2]
    feature_spec = load_feature_spec(root / "configs/preprocessing/mimii_due_pump_features_v1.toml", root)
    spec = load_compact_cnn_spec(root / "configs/models/compact_cnn_v1.toml", root)
    rng = np.random.default_rng(19)
    matrix = rng.standard_normal((5, 5, spec.embedding_dimension)).astype(np.float32)
    matrix /= np.linalg.norm(matrix, axis=2, keepdims=True)
    encoder = CompactSectionEncoder(spec).eval()
    standardizer = SpectralStandardizer(np.zeros(spec.mel_bins), np.ones(spec.mel_bins), 0)
    detector = B5KnnDetector(SimpleNamespace(encoder=encoder, standardizer=standardizer),
                             spec, feature_spec, NormalNeighborBank((matrix, matrix, matrix)), 2.0)
    waveform = _wav_bytes(0.3 * np.sin(2 * np.pi * 190 * np.arange(160000) / 16000))
    old_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        score, alarm, durations = detector.score(waveform, "00")
        assert not alarm
        detector.threshold = score
        assert detector.score(waveform, "00")[:2] == (score, True)
        assert durations["end_to_end_ms"] >= max(durations.values())
        with pytest.raises(ValueError, match="configured B5 pump section"):
            detector.score(waveform, "unknown")
    finally:
        torch.set_num_threads(old_threads)


def test_runtime_rejects_wrong_duration_and_truncation():
    with pytest.raises(ValueError, match="10-second"):
        decode_recording(_wav_bytes(np.zeros(32000)))
    with pytest.raises(ValueError, match="Truncated"):
        decode_recording(_wav_bytes(np.zeros(160000))[:-16])
