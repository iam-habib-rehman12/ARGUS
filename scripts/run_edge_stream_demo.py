"""Run an end-to-end edge monitoring demonstration (PSD §26–28).

Synthesizes a 60-second (6-recording) continuous audio stream containing normal
operation followed by an anomalous episode, runs the Static Calibrated INT8 B5 +
INT8 Cosine 5-NN detector through `EdgeMonitoringAgent`, persists events to a
SQLite WAL outbox, syncs to an in-process `MonitoringApp`, and prints the full
JSON telemetry receipt + dashboard check.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import wave

import numpy as np
import torch

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPOSITORY_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from argus.api.service import MonitoringApp  # noqa: E402
from argus.api.storage import MonitoringStorage  # noqa: E402
from argus.edge.agent import EdgeMonitoringAgent  # noqa: E402
from argus.edge.calibration import load_frozen_b5_encoder  # noqa: E402
from argus.edge.onnx_int8_deployment import (  # noqa: E402
    QuantizedNormalNeighborBank,
    calibrate_and_quantize_encoder_static_int8,
)
from argus.edge.outbox import EdgeSQLiteOutbox, OutboxItem  # noqa: E402
from argus.features.logmel import load_feature_spec  # noqa: E402
from argus.features.logmel_cache import make_logmel_kernel  # noqa: E402
from argus.models.b5_cosine_knn import NormalNeighborBank  # noqa: E402
from argus.models.compact_cnn import (  # noqa: E402
    CompactSectionEncoder,
    fit_spectral_standardizer,
    load_compact_cnn_spec,
)
from argus.models.matched_reference_fit_runner import _features_for_parent  # noqa: E402


MODEL_CONFIG = REPOSITORY_ROOT / "configs/models/compact_cnn_v1.toml"
FEATURES_CONFIG = REPOSITORY_ROOT / "configs/preprocessing/mimii_due_pump_features_v1.toml"
FROZEN_TREATMENT_STATE = (
    REPOSITORY_ROOT / "outputs/b5_paired_fit_launch_v1/frozen/22082026-treatment.npz"
)


def _write_pcm16_wav(path: Path, samples: np.ndarray, sample_rate: int = 16_000) -> None:
    clipped = np.clip(samples, -1.0, 1.0)
    pcm = np.rint(clipped * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


def run_generated_end_to_end_demo() -> dict[str, object]:
    """Execute a complete 60s stream -> Static INT8 B5+5NN -> Debounce -> Outbox -> Dashboard slice."""
    spec = load_compact_cnn_spec(MODEL_CONFIG, REPOSITORY_ROOT)
    feature_spec = load_feature_spec(FEATURES_CONFIG, REPOSITORY_ROOT)
    kernel = make_logmel_kernel(feature_spec)

    rng = np.random.default_rng(20261216)
    t = np.arange(160_000, dtype=np.float64) / 16_000.0
    normal_tone = (
        0.28 * np.sin(2.0 * np.pi * 220.0 * t) + 0.08 * np.sin(2.0 * np.pi * 440.0 * t)
    ).astype(np.float32)
    anomalous_tone = (
        normal_tone + 0.35 * np.sin(2.0 * np.pi * 2150.0 * t)
    ).astype(np.float32)

    train_feats = []
    for _ in range(6):
        clip = normal_tone + rng.normal(0.0, 0.005, size=normal_tone.shape).astype(np.float32)
        buf = np.empty((5, spec.time_frames, spec.mel_bins), dtype=np.float32)
        _features_for_parent(clip, feature_spec, kernel, buf)
        train_feats.append(buf)
    train_matrix = np.concatenate(train_feats, axis=0)

    if FROZEN_TREATMENT_STATE.is_file():
        frozen = load_frozen_b5_encoder(FROZEN_TREATMENT_STATE, spec)
        encoder = frozen.encoder.eval()
        standardizer = frozen.standardizer
    else:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(22082026)
            encoder = CompactSectionEncoder(replace(spec, random_seed=22082026))
        standardizer = fit_spectral_standardizer(train_matrix, spec.time_frames, spec.mel_bins)
        # Ensure random-init fallback produces distinct embeddings without external weights
        with torch.no_grad():
            for module in encoder.modules():
                if isinstance(module, torch.nn.BatchNorm2d):
                    module.weight.fill_(1.0)
                    module.bias.zero_()
            encoder.embedding.bias.zero_()
            encoder.embedding.weight.mul_(4.0)
        encoder.train()
        with torch.no_grad():
            for _ in range(8):
                encoder(
                    torch.from_numpy(
                        standardizer.transform(train_matrix, spec.time_frames, spec.mel_bins)
                    )
                )
        encoder.eval()

    train_std = standardizer.transform(train_matrix, spec.time_frames, spec.mel_bins)

    with torch.no_grad():
        _, emb = encoder(torch.from_numpy(train_std))
        emb_np = emb.numpy().astype(np.float32)
        emb_np /= np.linalg.norm(emb_np, axis=1, keepdims=True)
        bank_vecs = emb_np.reshape(6, 5, spec.embedding_dimension)

    fp32_bank = NormalNeighborBank((bank_vecs, bank_vecs, bank_vecs))
    int8_bank = QuantizedNormalNeighborBank.from_fp32_bank(fp32_bank)
    int8_encoder, int8_enc_bytes, _ = calibrate_and_quantize_encoder_static_int8(
        encoder,
        train_std,
        calibration_split_roles=["model_train_source_normal"] * len(train_std),
    )

    cal_clip = normal_tone + rng.normal(0.0, 0.005, size=normal_tone.shape).astype(np.float32)
    cal_buf = np.empty((5, spec.time_frames, spec.mel_bins), dtype=np.float32)
    _features_for_parent(cal_clip, feature_spec, kernel, cal_buf)
    cal_std = standardizer.transform(cal_buf, spec.time_frames, spec.mel_bins)
    with torch.no_grad():
        _, cal_emb = int8_encoder(torch.from_numpy(cal_std))
    normal_score = float(np.mean(int8_bank.scores(cal_emb.numpy(), np.zeros(5, dtype=np.int64))))
    if FROZEN_TREATMENT_STATE.is_file():
        threshold = max(normal_score * 1.25, normal_score + 0.005)
    else:
        threshold = normal_score + 0.0000022

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        wav_dir = tmp_dir / "stream"
        wav_dir.mkdir()
        clips = [
            normal_tone + rng.normal(0.0, 0.005, size=normal_tone.shape).astype(np.float32),
            normal_tone + rng.normal(0.0, 0.005, size=normal_tone.shape).astype(np.float32),
            anomalous_tone + rng.normal(0.0, 0.005, size=anomalous_tone.shape).astype(np.float32),
            anomalous_tone + rng.normal(0.0, 0.005, size=anomalous_tone.shape).astype(np.float32),
            normal_tone + rng.normal(0.0, 0.005, size=normal_tone.shape).astype(np.float32),
            normal_tone + rng.normal(0.0, 0.005, size=normal_tone.shape).astype(np.float32),
        ]
        wav_paths: list[Path] = []
        for i, sig in enumerate(clips):
            p = wav_dir / f"seg_{i:02d}.wav"
            _write_pcm16_wav(p, sig)
            wav_paths.append(p)

        outbox = EdgeSQLiteOutbox(tmp_dir / "edge_outbox.sqlite3")
        storage = MonitoringStorage(tmp_dir / "backend.sqlite3")
        api = MonitoringApp(storage)
        try:
            api.handle(
                "POST",
                "/api/v1/devices",
                json_body={
                    "device_id": "edge-demo-01",
                    "display_name": "Demo Pump Node 01",
                    "machine_type": "pump",
                    "section": "00",
                    "location_label": "MUET Lab Bench",
                    "hardware": "Simulated Edge CPU",
                    "microphone": "16kHz Mono PCM16",
                    "software_version": "0.1.0",
                    "last_seen_utc": 1_700_000_000.0,
                },
            )
            api.handle(
                "POST",
                "/api/v1/models",
                json_body={
                    "model_version_id": "b5-cosine-5nn-static-int8-demo",
                    "model_sha256": hashlib.sha256(b"demo-model").hexdigest(),
                    "config_sha256": hashlib.sha256(MODEL_CONFIG.read_bytes()).hexdigest(),
                    "training_manifest_sha256": hashlib.sha256(b"synthetic-demo").hexdigest(),
                    "preprocessing_version": "mimii-due-pump-features-v1",
                    "scorer_type": "parent_distinct_cosine_5nn",
                    "quantization_type": "static_int8_encoder_int8_bank",
                    "threshold": threshold,
                    "deployed_at_utc": 1_700_000_000.0,
                },
            )

            agent = EdgeMonitoringAgent(
                device_id="edge-demo-01",
                section="00",
                model_version_id="b5-cosine-5nn-static-int8-demo",
                model_spec=spec,
                feature_spec=feature_spec,
                standardizer=standardizer,
                neighbor_bank=int8_bank,
                threshold=threshold,
                outbox=outbox,
                encoder=int8_encoder,
            )

            routes = {
                "score": "/api/v1/scores",
                "event": "/api/v1/events",
                "health": "/api/v1/health",
            }

            def in_process_sender(item: OutboxItem) -> bool:
                status, _, _ = api.handle(
                    "POST",
                    routes[item.kind],
                    json_body={"item_uuid": item.item_uuid, **dict(item.payload)},
                )
                return 200 <= status < 300

            summary = agent.stream_wav_files(wav_paths, sender=in_process_sender)
            dash_code, _, dash_html = api.handle("GET", "/")
            dash_summary = storage.dashboard_summary()
            return {
                "status": "completed",
                "evidence_type": "generated_end_to_end_edge_to_dashboard_smoke",
                "int8_encoder_bytes": int8_enc_bytes,
                "int8_bank_bytes": int8_bank.nbytes,
                "slices_scored": summary.slices_scored,
                "slices_above_threshold": summary.slices_above_threshold,
                "closed_episode_count": len(summary.closed_episodes),
                "false_alarms_per_hour": summary.false_alarms_per_hour,
                "pending_outbox_items": summary.pending_outbox_items,
                "dashboard_http_status": dash_code,
                "dashboard_contains_svg_timeline": "<svg" in str(dash_html),
                "persisted_score_count": len(dash_summary["recent_scores"]),
                "persisted_event_count": len(dash_summary["recent_events"]),
            }
        finally:
            outbox.close()
            storage.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--generated",
        action="store_true",
        default=True,
        help="Run the self-contained 60s generated edge-to-dashboard pipeline check.",
    )
    parser.parse_args()
    result = run_generated_end_to_end_demo()
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return 0 if result["dashboard_http_status"] == 200 and result["persisted_score_count"] == 6 else 1


if __name__ == "__main__":
    raise SystemExit(main())
