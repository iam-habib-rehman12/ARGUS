"""On-device 'Learn Normal' machine calibration and frozen B5 loader (PSD v3.0, Gate E1).

Enables plug-and-play deployment on any real rotating industrial machine (motor,
pump, fan, compressor) without retraining the neural encoder:

1. `load_frozen_b5_encoder(state_npz_path, model_spec)`:
   Loads the frozen DEMAND noise-trained B5 CompactSectionEncoder weights and
   training-normal SpectralStandardizer directly from the saved `.npz` archive.
2. `LocalMachineNeighborBank`:
   Single-machine symmetric INT8 Cosine k-NN normal reference bank (pure NumPy,
   zero PyTorch dependency at scoring time) that exposes the exact `.scores(embeddings, labels)`
   interface consumed by `EdgeMonitoringAgent`.
3. `calibrate_machine_from_audio(...)`:
   Slices 30–60 seconds of normal machine audio into 2.0 s windows (16 kHz mono),
   rejects clipped or silent windows, extracts 128-D embeddings, builds a
   `LocalMachineNeighborBank`, computes leave-one-out normal calibration scores,
   and derives a conservative normal-only threshold (`quantile + margin`).
4. `save_machine_profile(...)` / `load_machine_profile(...)`:
   Persists and reloads a portable self-contained machine profile directory
   (`profile.json` + `normal_bank.npz`) under gitignored `outputs/profiles/`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import time
from typing import Callable, Sequence

import numpy as np
import torch

from argus.audio.matched_reference_waveform_buffers import SAMPLE_RATE_HZ, WINDOW_SAMPLES
from argus.features.logmel import FeatureSpec
from argus.features.logmel_cache import extract_logmel_matrix, make_logmel_kernel
from argus.models.compact_cnn import (
    CompactCnnSpec,
    CompactSectionEncoder,
    SpectralStandardizer,
)


DEFAULT_LOCAL_NEIGHBORS = 5
MIN_CALIBRATION_WINDOWS = 6
DEFAULT_CLIPPING_THRESHOLD = 0.999
DEFAULT_SILENCE_RMS_THRESHOLD = 1.0e-5


def _l2_normalize_rows(matrix: np.ndarray) -> np.ndarray:
    arr = np.asarray(matrix, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] == 0 or not np.all(np.isfinite(arr)):
        raise ValueError("Expected non-empty finite 2-D embedding matrix")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    if np.any(norms <= 0.0):
        raise ValueError("Zero-norm embedding encountered during normalization")
    return arr / norms


@dataclass(frozen=True)
class LocalMachineNeighborBank:
    """Single-machine INT8-quantized Cosine k-NN bank (pure NumPy runtime).

    Stores `N` L2-normalized 128-D normal embeddings quantized to `int8` (`round(u * 127)`),
    requiring only `128 bytes` per 2-second normal window (`~3.8 KiB` for 60 seconds).
    """

    vectors_int8: np.ndarray
    k_neighbors: int = DEFAULT_LOCAL_NEIGHBORS
    scale: float = 1.0 / 127.0

    def __post_init__(self) -> None:
        arr = np.asarray(self.vectors_int8)
        if arr.ndim != 2 or arr.dtype != np.int8:
            raise ValueError("vectors_int8 must be a 2-D int8 array")
        if arr.shape[0] < 2:
            raise ValueError("LocalMachineNeighborBank requires at least 2 reference windows")
        if not (1 <= self.k_neighbors <= arr.shape[0]):
            raise ValueError(
                f"k_neighbors={self.k_neighbors} must be in [1, {arr.shape[0]}]"
            )

    @classmethod
    def from_fp32_embeddings(
        cls,
        embeddings: np.ndarray,
        *,
        k_neighbors: int = DEFAULT_LOCAL_NEIGHBORS,
    ) -> "LocalMachineNeighborBank":
        unit = _l2_normalize_rows(embeddings)
        if unit.shape[0] < 2:
            raise ValueError("Need at least 2 valid normal windows to build local bank")
        effective_k = min(int(k_neighbors), int(unit.shape[0]))
        q = np.clip(np.rint(unit * 127.0), -127.0, 127.0).astype(np.int8)
        q.setflags(write=False)
        return cls(vectors_int8=q, k_neighbors=effective_k)

    @property
    def window_count(self) -> int:
        return int(self.vectors_int8.shape[0])

    @property
    def embedding_dim(self) -> int:
        return int(self.vectors_int8.shape[1])

    @property
    def nbytes(self) -> int:
        return int(self.vectors_int8.nbytes)

    def _dequantized_unit(self) -> np.ndarray:
        deq = self.vectors_int8.astype(np.float32) * np.float32(self.scale)
        norms = np.linalg.norm(deq, axis=1, keepdims=True)
        return deq / np.maximum(norms, np.float32(1.0e-12))

    def scores(
        self,
        embeddings: np.ndarray,
        labels: Sequence[int] | np.ndarray | None = None,
    ) -> np.ndarray:
        """Compute Cosine k-NN distance `1 - mean(top_k_cosine_similarity)` for each row."""
        del labels  # Single-machine local bank is machine-scoped, not MIMII-section-scoped.
        unit = _l2_normalize_rows(embeddings)
        if unit.shape[1] != self.embedding_dim:
            raise ValueError(
                f"Embedding dim {unit.shape[1]} differs from bank dim {self.embedding_dim}"
            )
        ref = self._dequantized_unit()
        k = min(self.k_neighbors, ref.shape[0])
        sim = unit @ ref.T  # (Q, N)
        if k == ref.shape[0]:
            top_k = sim
        else:
            top_k = np.partition(sim, ref.shape[0] - k, axis=1)[:, -k:]
        return (1.0 - np.clip(top_k, -1.0, 1.0)).mean(axis=1, dtype=np.float64)

    def leave_one_out_scores(self) -> np.ndarray:
        """Compute out-of-sample Cosine k-NN scores for every window inside the bank."""
        ref = self._dequantized_unit()
        n = ref.shape[0]
        if n < 2:
            raise ValueError("Leave-one-out scoring requires at least 2 reference windows")
        k = min(self.k_neighbors, n - 1)
        sim = ref @ ref.T
        np.fill_diagonal(sim, -np.inf)
        top_k = np.partition(sim, n - k, axis=1)[:, -k:]
        return (1.0 - np.clip(top_k, -1.0, 1.0)).mean(axis=1, dtype=np.float64)


@dataclass(frozen=True)
class LoadedFrozenB5:
    """Restored frozen B5 encoder + training-normal standardizer + file SHA-256."""

    encoder: CompactSectionEncoder
    standardizer: SpectralStandardizer
    state_sha256: str
    state_path: str


def load_frozen_b5_encoder(
    state_npz_path: Path | str,
    model_spec: CompactCnnSpec,
) -> LoadedFrozenB5:
    """Load frozen DEMAND-trained B5 weights & SpectralStandardizer from a `.npz` archive."""
    path = Path(state_npz_path)
    if not path.is_file():
        raise FileNotFoundError(f"Frozen B5 state archive not found: {path}")
    raw_bytes = path.read_bytes()
    state_sha = hashlib.sha256(raw_bytes).hexdigest()

    encoder = CompactSectionEncoder(model_spec).eval()
    with np.load(path) as archive:
        state_dict = encoder.state_dict()
        loaded_tensors = {}
        for key, template in state_dict.items():
            npz_key = f"encoder.{key}"
            if npz_key not in archive:
                raise KeyError(f"Missing encoder parameter {npz_key!r} in {path.name}")
            arr = np.asarray(archive[npz_key])
            if tuple(arr.shape) != tuple(template.shape):
                raise ValueError(
                    f"Shape mismatch for {npz_key}: expected {tuple(template.shape)}, got {tuple(arr.shape)}"
                )
            loaded_tensors[key] = torch.from_numpy(arr.copy()).to(dtype=template.dtype)
        encoder.load_state_dict(loaded_tensors, strict=True)
        encoder.eval()

        mean = np.asarray(archive["normalizer_mean"], dtype=np.float64).copy()
        scale = np.asarray(archive["normalizer_scale"], dtype=np.float64).copy()
        mean.setflags(write=False)
        scale.setflags(write=False)

    standardizer = SpectralStandardizer(
        mean=mean,
        scale=scale,
        zero_scale_mel_count=int(np.sum(scale == 1.0)),
    )
    return LoadedFrozenB5(
        encoder=encoder,
        standardizer=standardizer,
        state_sha256=state_sha,
        state_path=str(path),
    )


@dataclass(frozen=True)
class MachineProfileMetadata:
    """Serializable metadata describing one calibrated machine normal profile."""

    profile_version: int
    machine_id: str
    display_name: str
    machine_type: str
    location_label: str
    hardware: str
    microphone: str
    model_version_id: str
    encoder_state_sha256: str
    preprocessing_version: str
    calibrated_at_utc: float
    sample_rate_hz: int
    window_samples: int
    k_neighbors: int
    total_windows_captured: int
    accepted_normal_windows: int
    rejected_clipped_windows: int
    rejected_silent_windows: int
    calibration_quantile: float
    threshold_margin_factor: float
    min_threshold_margin: float
    loo_score_median: float
    loo_score_p95: float
    loo_score_max: float
    threshold: float
    bank_sha256: str
    trimmed_outlier_windows: int = 0


@dataclass(frozen=True)
class CalibratedMachineProfile:
    """In-memory bundle combining metadata, standardizer, and quantized normal bank."""

    metadata: MachineProfileMetadata
    standardizer: SpectralStandardizer
    bank: LocalMachineNeighborBank


def calibrate_machine_from_audio(
    samples_float32: np.ndarray,
    *,
    machine_id: str,
    display_name: str,
    machine_type: str,
    location_label: str,
    hardware: str,
    microphone: str,
    model_version_id: str,
    encoder_state_sha256: str,
    model_spec: CompactCnnSpec,
    feature_spec: FeatureSpec,
    standardizer: SpectralStandardizer,
    encoder: torch.nn.Module | None = None,
    embed_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    k_neighbors: int = DEFAULT_LOCAL_NEIGHBORS,
    calibration_quantile: float = 0.95,
    threshold_margin_factor: float = 1.25,
    min_threshold_margin: float = 0.015,
    clipping_threshold: float = DEFAULT_CLIPPING_THRESHOLD,
    silence_rms_threshold: float = DEFAULT_SILENCE_RMS_THRESHOLD,
    min_accepted_windows: int = MIN_CALIBRATION_WINDOWS,
    outlier_trim_count: int = 0,
    outlier_trim_fraction: float = 0.0,
    calibrated_at_utc: float | None = None,
) -> CalibratedMachineProfile:
    """Calibrate a local normal reference bank + threshold from continuous 16 kHz mono audio."""
    if not machine_id.strip():
        raise ValueError("machine_id must be non-empty")
    if (encoder is None) == (embed_fn is None):
        raise ValueError("Provide exactly one of `encoder` or `embed_fn`")
    if not (0.5 <= calibration_quantile <= 1.0):
        raise ValueError("calibration_quantile must be in [0.5, 1.0]")
    if threshold_margin_factor < 1.0 or min_threshold_margin < 0.0:
        raise ValueError("Invalid threshold margin configuration")
    if outlier_trim_count < 0 or not (0.0 <= outlier_trim_fraction < 0.5):
        raise ValueError(
            "outlier_trim_count must be >= 0 and outlier_trim_fraction must be in [0.0, 0.5)"
        )

    arr = np.asarray(samples_float32, dtype=np.float32)
    if arr.ndim != 1 or not np.all(np.isfinite(arr)):
        raise ValueError("Calibration audio must be a finite 1-D float32 mono waveform")

    total_windows = int(arr.size // WINDOW_SAMPLES)
    if total_windows < min_accepted_windows:
        raise ValueError(
            f"Calibration audio too short: got {total_windows} complete 2s windows "
            f"({arr.size / SAMPLE_RATE_HZ:.1f}s); need at least {min_accepted_windows} windows "
            f"({min_accepted_windows * 2}s)"
        )

    kernel = make_logmel_kernel(feature_spec)
    accepted_features: list[np.ndarray] = []
    rejected_clipped = 0
    rejected_silent = 0

    for idx in range(total_windows):
        window = arr[idx * WINDOW_SAMPLES : (idx + 1) * WINDOW_SAMPLES]
        peak = float(np.max(np.abs(window)))
        rms = float(np.sqrt(np.mean(np.square(window, dtype=np.float64))))
        if peak >= clipping_threshold:
            rejected_clipped += 1
            continue
        if rms <= silence_rms_threshold:
            rejected_silent += 1
            continue
        accepted_features.append(extract_logmel_matrix(window, feature_spec, kernel))

    if len(accepted_features) < min_accepted_windows:
        raise ValueError(
            f"Only {len(accepted_features)} usable normal windows remained after rejecting "
            f"{rejected_clipped} clipped and {rejected_silent} silent windows "
            f"(minimum required: {min_accepted_windows})"
        )

    feature_tensor = np.stack(accepted_features, axis=0).astype(np.float32, copy=False)
    standardized = standardizer.transform(
        feature_tensor, model_spec.time_frames, model_spec.mel_bins
    )

    if embed_fn is not None:
        embeddings = np.asarray(embed_fn(standardized), dtype=np.float32)
    else:
        assert encoder is not None
        encoder.eval()
        with torch.no_grad():
            out = encoder(torch.from_numpy(standardized))
            emb = out[1] if isinstance(out, tuple) else out
            embeddings = emb.detach().cpu().numpy().astype(np.float32)

    effective_k = min(int(k_neighbors), max(1, len(accepted_features) - 1))
    bank = LocalMachineNeighborBank.from_fp32_embeddings(
        embeddings, k_neighbors=effective_k
    )
    loo_scores = bank.leave_one_out_scores()

    requested_trim = max(
        int(outlier_trim_count),
        int(np.floor(float(outlier_trim_fraction) * len(embeddings))),
    )
    max_safe_trim = max(0, len(embeddings) - int(min_accepted_windows))
    actual_trim = min(requested_trim, max_safe_trim)
    if actual_trim > 0:
        keep_indices = np.sort(
            np.argsort(loo_scores, kind="mergesort")[: len(embeddings) - actual_trim]
        )
        embeddings = embeddings[keep_indices]
        effective_k = min(int(k_neighbors), max(1, len(embeddings) - 1))
        bank = LocalMachineNeighborBank.from_fp32_embeddings(
            embeddings, k_neighbors=effective_k
        )
        loo_scores = bank.leave_one_out_scores()

    q_val = float(np.quantile(loo_scores, calibration_quantile))
    p50 = float(np.median(loo_scores))
    p95 = float(np.quantile(loo_scores, 0.95))
    max_s = float(np.max(loo_scores))
    threshold = float(max(q_val * threshold_margin_factor, q_val + min_threshold_margin))

    bank_sha = hashlib.sha256(bank.vectors_int8.tobytes()).hexdigest()
    meta = MachineProfileMetadata(
        profile_version=1,
        machine_id=machine_id.strip(),
        display_name=display_name.strip() or machine_id.strip(),
        machine_type=machine_type.strip() or "rotating_machine",
        location_label=location_label.strip() or "local_bench",
        hardware=hardware.strip() or "edge_node",
        microphone=microphone.strip() or "16kHz_mono_mic",
        model_version_id=model_version_id.strip(),
        encoder_state_sha256=encoder_state_sha256.strip(),
        preprocessing_version=feature_spec.feature_config_id,
        calibrated_at_utc=float(time.time() if calibrated_at_utc is None else calibrated_at_utc),
        sample_rate_hz=SAMPLE_RATE_HZ,
        window_samples=WINDOW_SAMPLES,
        k_neighbors=bank.k_neighbors,
        total_windows_captured=total_windows,
        accepted_normal_windows=bank.window_count,
        rejected_clipped_windows=rejected_clipped,
        rejected_silent_windows=rejected_silent,
        calibration_quantile=float(calibration_quantile),
        threshold_margin_factor=float(threshold_margin_factor),
        min_threshold_margin=float(min_threshold_margin),
        loo_score_median=p50,
        loo_score_p95=p95,
        loo_score_max=max_s,
        threshold=threshold,
        bank_sha256=bank_sha,
        trimmed_outlier_windows=actual_trim,
    )
    return CalibratedMachineProfile(
        metadata=meta,
        standardizer=standardizer,
        bank=bank,
    )


def save_machine_profile(
    profile: CalibratedMachineProfile,
    profile_dir: Path | str,
) -> tuple[Path, Path]:
    """Write `profile.json` and `normal_bank.npz` to `profile_dir` (must stay in gitignored outputs/)."""
    root = Path(profile_dir)
    root.mkdir(parents=True, exist_ok=True)
    meta_path = root / "profile.json"
    bank_path = root / "normal_bank.npz"

    np.savez(
        bank_path,
        vectors_int8=profile.bank.vectors_int8,
        normalizer_mean=profile.standardizer.mean,
        normalizer_scale=profile.standardizer.scale,
    )
    serialized = json.dumps(
        asdict(profile.metadata), indent=2, sort_keys=True, allow_nan=False
    )
    meta_path.write_text(serialized + chr(10), encoding="utf-8")
    return meta_path, bank_path


def load_machine_profile(profile_dir: Path | str) -> CalibratedMachineProfile:
    """Reload and integrity-verify a saved local machine profile."""
    root = Path(profile_dir)
    meta_path = root / "profile.json"
    bank_path = root / "normal_bank.npz"
    if not meta_path.is_file() or not bank_path.is_file():
        raise FileNotFoundError(f"Incomplete machine profile directory: {root}")

    raw_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if "trimmed_outlier_windows" not in raw_meta:
        raw_meta["trimmed_outlier_windows"] = 0
    meta = MachineProfileMetadata(**raw_meta)

    with np.load(bank_path) as archive:
        vectors_int8 = np.asarray(archive["vectors_int8"], dtype=np.int8).copy()
        vectors_int8.setflags(write=False)
        mean = np.asarray(archive["normalizer_mean"], dtype=np.float64).copy()
        scale = np.asarray(archive["normalizer_scale"], dtype=np.float64).copy()
        mean.setflags(write=False)
        scale.setflags(write=False)

    observed_sha = hashlib.sha256(vectors_int8.tobytes()).hexdigest()
    if observed_sha != meta.bank_sha256:
        raise ValueError(
            f"Normal bank SHA-256 mismatch for {meta.machine_id!r}: expected {meta.bank_sha256}, got {observed_sha}"
        )

    bank = LocalMachineNeighborBank(
        vectors_int8=vectors_int8,
        k_neighbors=meta.k_neighbors,
    )
    standardizer = SpectralStandardizer(
        mean=mean,
        scale=scale,
        zero_scale_mel_count=int(np.sum(scale == 1.0)),
    )
    return CalibratedMachineProfile(
        metadata=meta,
        standardizer=standardizer,
        bank=bank,
    )


def list_saved_machine_profiles(
    profiles_root: Path | str,
) -> list[dict[str, object]]:
    """List all valid calibrated machine profiles under `profiles_root`."""
    root = Path(profiles_root)
    if not root.is_dir():
        return []
    entries: list[dict[str, object]] = []
    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue
        if not (child / "profile.json").is_file() or not (child / "normal_bank.npz").is_file():
            continue
        profile = load_machine_profile(child)
        m = profile.metadata
        entries.append(
            {
                "machine_id": m.machine_id,
                "display_name": m.display_name,
                "machine_type": m.machine_type,
                "location_label": m.location_label,
                "calibrated_at_utc": m.calibrated_at_utc,
                "accepted_normal_windows": m.accepted_normal_windows,
                "trimmed_outlier_windows": m.trimmed_outlier_windows,
                "bank_bytes": profile.bank.nbytes,
                "loo_score_median": round(m.loo_score_median, 5),
                "loo_score_p95": round(m.loo_score_p95, 5),
                "threshold": round(m.threshold, 5),
                "profile_dir": str(child),
            }
        )
    return entries


def delete_machine_profile(
    profiles_root: Path | str,
    machine_id: str,
) -> Path:
    """Safely delete a saved machine profile directory (`profile.json` + `normal_bank.npz`)."""
    clean_id = machine_id.strip()
    if not clean_id or "/" in clean_id or chr(92) in clean_id or clean_id in {".", ".."}:
        raise ValueError(f"Unsafe or invalid machine_id: {machine_id!r}")
    root = Path(profiles_root).resolve()
    target = (root / clean_id).resolve()
    if target == root or not target.is_relative_to(root):
        raise ValueError(f"Profile path escapes profiles_root: {machine_id!r}")
    if not target.is_dir():
        raise FileNotFoundError(f"Machine profile not found: {clean_id!r}")
    for fname in ("profile.json", "normal_bank.npz"):
        fp = target / fname
        if fp.is_file():
            fp.unlink()
    target.rmdir()
    return target
