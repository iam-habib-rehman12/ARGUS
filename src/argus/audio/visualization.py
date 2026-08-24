"""Deterministic Day 10 waveform, spectrum, and log-mel sanity plots."""

from __future__ import annotations

from collections import Counter
import csv
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import tomllib
from typing import Iterable, Mapping
from uuid import uuid4

import numpy as np
from PIL import Image, ImageDraw, ImageFont, __version__ as PILLOW_VERSION

from argus.audio.waveform import (
    WindowBounds,
    decode_verified_waveform,
    extract_window_samples,
    load_waveform_spec,
)
from argus.data.audio_audit import AUDIT_COLUMNS
from argus.data.leakage import (
    STRICT_DG,
    load_and_validate_recordings,
    load_leakage_spec,
    recording_index,
    validate_derivative_records,
)
from argus.data.manifest import sha256_text_lf
from argus.features.logmel import (
    LINEAGE_COLUMNS,
    NUMPY_VERSION,
    FeatureResult,
    extract_window_features,
    load_feature_spec,
    restore_window_manifest_types,
)


VISUAL_NUMPY_VERSION = "2.3.5"
VISUAL_PILLOW_VERSION = "12.3.0"


@dataclass(frozen=True)
class VisualSpec:
    """Frozen selection, rendering, output, and scope conventions."""

    repository_root: Path
    visual_config_id: str
    builder_id: str
    numpy_version: str
    pillow_version: str
    feature_config_path: Path
    feature_csv_path: Path
    feature_metadata_path: Path
    sections: tuple[str, ...]
    selection_method: str
    selection_role: str
    selection_domain: str
    selection_condition: str
    synthetic_frequency_hz: float
    synthetic_amplitude: float
    synthetic_duration_samples: int
    image_width: int
    image_height: int
    waveform_minimum: float
    waveform_maximum: float
    spectrum_minimum_db: float
    spectrum_maximum_db: float
    log_mel_minimum_db: float
    log_mel_maximum_db: float
    output_directory: Path
    metadata_path: Path


@dataclass(frozen=True)
class VisualArtifact:
    """One rendered image and the numerical facts used for inspection."""

    artifact_kind: str
    output_path: Path
    png_bytes: bytes
    parent_window_id: str
    parent_file_id: str
    section: str
    metrics: Mapping[str, float]


def _repository_path(repository_root: Path, value: object, field: str) -> Path:
    candidate = Path(str(value))
    if candidate.is_absolute() or ".." in candidate.parts:
        raise ValueError(f"{field} must be repository-relative: {value!r}")
    return repository_root / candidate


def _portable_path(path: Path, repository_root: Path) -> str:
    try:
        return path.resolve().relative_to(repository_root.resolve()).as_posix()
    except ValueError as exc:
        raise ValueError(f"Path is outside the repository: {path}") from exc


def load_visual_spec(config_path: Path, repository_root: Path) -> VisualSpec:
    """Load Day 10 policy and reject methodological or scope drift."""

    payload = tomllib.loads(config_path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1:
        raise ValueError("Unsupported visual configuration schema")
    if payload.get("visual_config_id") != "mimii-due-pump-visual-v1":
        raise ValueError("Unreviewed visual configuration identity")
    if payload.get("builder_id") != "argus-audio-visual-sanity-builder-v1":
        raise ValueError("Unreviewed visual builder identity")

    runtime = payload["runtime"]
    if runtime.get("numpy_version") != VISUAL_NUMPY_VERSION:
        raise ValueError("Visual runtime must pin NumPy 2.3.5")
    if runtime.get("pillow_version") != VISUAL_PILLOW_VERSION:
        raise ValueError("Visual runtime must pin Pillow 12.3.0")

    selection = payload["selection"]
    expected_selection = {
        "method": "closest_to_section_median_rms",
        "sections": ["00", "01", "02"],
        "windows_per_section": 1,
        "tie_breaker": "parent_window_id_ascending",
        "required_role": "model_train_source_normal",
        "required_domain": "source",
        "required_condition": "normal",
    }
    for field, expected in expected_selection.items():
        if selection.get(field) != expected:
            raise ValueError(f"Unreviewed visual selection convention: {field}")

    synthetic = payload["synthetic_reference"]
    expected_synthetic = {
        "include": True,
        "kind": "sine",
        "frequency_hz": 1_000.0,
        "amplitude": 0.5,
        "duration_samples": 32_000,
        "phase_radians": 0.0,
    }
    for field, expected in expected_synthetic.items():
        if synthetic.get(field) != expected:
            raise ValueError(f"Unreviewed synthetic convention: {field}")

    plot = payload["plot"]
    expected_plot = {
        "format": "PNG",
        "width_pixels": 1_600,
        "height_pixels": 1_200,
        "waveform_minimum": -1.0,
        "waveform_maximum": 1.0,
        "spectrum_minimum_db": -100.0,
        "spectrum_maximum_db": 30.0,
        "log_mel_minimum_db": -100.0,
        "log_mel_maximum_db": 30.0,
        "heatmap_interpolation": "nearest",
        "color_map": "viridis_fixed_v1",
    }
    for field, expected in expected_plot.items():
        if plot.get(field) != expected:
            raise ValueError(f"Unreviewed visual plot convention: {field}")

    scope = payload["scope"]
    if scope.get("create_visual_sanity_plots") is not True or scope.get(
        "select_from_approved_training_smoke_only"
    ) is not True:
        raise ValueError("Day 10 must enable only approved visual inspection")
    allowed_true = {
        "create_visual_sanity_plots",
        "select_from_approved_training_smoke_only",
    }
    prohibited = {
        field
        for field, value in scope.items()
        if field not in allowed_true and bool(value)
    }
    if prohibited:
        raise ValueError(f"Day 10 scope violation: {sorted(prohibited)}")

    source = payload["source"]
    output = payload["output"]
    output_directory = _repository_path(
        repository_root, output["directory"], "output.directory"
    )
    if not _portable_path(output_directory, repository_root).startswith(
        "outputs/figures/day10/"
    ):
        raise ValueError("Day 10 plots must stay in the ignored output boundary")
    return VisualSpec(
        repository_root=repository_root,
        visual_config_id=str(payload["visual_config_id"]),
        builder_id=str(payload["builder_id"]),
        numpy_version=str(runtime["numpy_version"]),
        pillow_version=str(runtime["pillow_version"]),
        feature_config_path=_repository_path(
            repository_root,
            source["feature_config_path"],
            "source.feature_config_path",
        ),
        feature_csv_path=_repository_path(
            repository_root, source["feature_csv_path"], "source.feature_csv_path"
        ),
        feature_metadata_path=_repository_path(
            repository_root,
            source["feature_metadata_path"],
            "source.feature_metadata_path",
        ),
        sections=tuple(str(value) for value in selection["sections"]),
        selection_method=str(selection["method"]),
        selection_role=str(selection["required_role"]),
        selection_domain=str(selection["required_domain"]),
        selection_condition=str(selection["required_condition"]),
        synthetic_frequency_hz=float(synthetic["frequency_hz"]),
        synthetic_amplitude=float(synthetic["amplitude"]),
        synthetic_duration_samples=int(synthetic["duration_samples"]),
        image_width=int(plot["width_pixels"]),
        image_height=int(plot["height_pixels"]),
        waveform_minimum=float(plot["waveform_minimum"]),
        waveform_maximum=float(plot["waveform_maximum"]),
        spectrum_minimum_db=float(plot["spectrum_minimum_db"]),
        spectrum_maximum_db=float(plot["spectrum_maximum_db"]),
        log_mel_minimum_db=float(plot["log_mel_minimum_db"]),
        log_mel_maximum_db=float(plot["log_mel_maximum_db"]),
        output_directory=output_directory,
        metadata_path=_repository_path(
            repository_root, output["metadata_path"], "output.metadata_path"
        ),
    )


def select_section_median_rms_rows(
    rows: Iterable[Mapping[str, object]], spec: VisualSpec
) -> tuple[Mapping[str, object], ...]:
    """Select one deterministic typical-energy training window per section."""

    candidates = tuple(rows)
    selected: list[Mapping[str, object]] = []
    for section in spec.sections:
        section_rows = [
            row
            for row in candidates
            if str(row.get("section")) == section
            and str(row.get("inherited_split_role")) == spec.selection_role
            and str(row.get("domain")) == spec.selection_domain
            and str(row.get("condition_label")) == spec.selection_condition
        ]
        if not section_rows:
            raise ValueError(f"No eligible visual candidates for section {section}")
        rms_values = [float(row["rms_mean"]) for row in section_rows]
        if any(not math.isfinite(value) for value in rms_values):
            raise ValueError(f"Non-finite RMS selection value in section {section}")
        median = float(statistics.median(rms_values))
        chosen = min(
            section_rows,
            key=lambda row: (
                round(abs(float(row["rms_mean"]) - median), 12),
                str(row["parent_window_id"]),
            ),
        )
        selected.append(dict(chosen, section_median_rms=f"{median:.9f}"))
    if len({str(row["parent_window_id"]) for row in selected}) != len(selected):
        raise ValueError("Visual selection contains a repeated parent window")
    return tuple(selected)


def _viridis_fixed(values: np.ndarray) -> np.ndarray:
    """Map normalized values through fixed viridis anchor colors."""

    normalized = np.clip(np.asarray(values, dtype=np.float64), 0.0, 1.0)
    anchors = np.asarray(
        [
            [68, 1, 84],
            [59, 82, 139],
            [33, 145, 140],
            [94, 201, 98],
            [253, 231, 37],
        ],
        dtype=np.float64,
    )
    positions = normalized * (anchors.shape[0] - 1)
    lower = np.floor(positions).astype(np.int64)
    upper = np.minimum(lower + 1, anchors.shape[0] - 1)
    weight = (positions - lower)[..., None]
    colors = anchors[lower] * (1.0 - weight) + anchors[upper] * weight
    return np.rint(colors).astype(np.uint8)


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    return ImageFont.load_default(size=size)


def _map_value(value: float, minimum: float, maximum: float, low: int, high: int) -> int:
    proportion = (value - minimum) / (maximum - minimum)
    return int(round(low + np.clip(proportion, 0.0, 1.0) * (high - low)))


def _draw_axes(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    x_ticks: Iterable[tuple[float, str]],
    y_ticks: Iterable[tuple[float, str]],
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    x_label: str,
    y_label: str,
) -> None:
    left, top, right, bottom = box
    axis = (30, 30, 30)
    grid = (215, 218, 221)
    font = _font(18)
    draw.rectangle(box, fill=(255, 255, 255), outline=axis, width=2)
    for value, label in x_ticks:
        x = _map_value(value, x_range[0], x_range[1], left, right)
        draw.line((x, top, x, bottom), fill=grid, width=1)
        draw.line((x, bottom, x, bottom + 7), fill=axis, width=2)
        text_box = draw.textbbox((0, 0), label, font=font)
        draw.text(
            (x - (text_box[2] - text_box[0]) / 2, bottom + 9),
            label,
            fill=axis,
            font=font,
        )
    for value, label in y_ticks:
        y = _map_value(value, y_range[0], y_range[1], bottom, top)
        draw.line((left, y, right, y), fill=grid, width=1)
        draw.line((left - 7, y, left, y), fill=axis, width=2)
        text_box = draw.textbbox((0, 0), label, font=font)
        draw.text(
            (left - 12 - (text_box[2] - text_box[0]), y - 10),
            label,
            fill=axis,
            font=font,
        )
    x_box = draw.textbbox((0, 0), x_label, font=font)
    draw.text(
        ((left + right - (x_box[2] - x_box[0])) / 2, bottom + 37),
        x_label,
        fill=axis,
        font=font,
    )
    draw.text((10, top + 4), y_label, fill=axis, font=font)


def render_audio_sanity_png(
    samples: np.ndarray,
    result: FeatureResult,
    spec: VisualSpec,
    *,
    title: str,
    subtitle: str,
) -> bytes:
    """Render fixed-axis waveform, mean spectrum, and log-mel panels."""

    values = np.asarray(samples, dtype=np.float64)
    if values.shape != (spec.synthetic_duration_samples,):
        raise ValueError("Visual waveform must contain exactly 32,000 samples")
    if not np.all(np.isfinite(values)):
        raise ValueError("Visual waveform contains non-finite values")

    image = Image.new("RGB", (spec.image_width, spec.image_height), (246, 247, 249))
    draw = ImageDraw.Draw(image)
    title_font = _font(28)
    subtitle_font = _font(18)
    draw.text((95, 20), title, fill=(25, 25, 25), font=title_font)
    draw.text((95, 60), subtitle, fill=(70, 70, 70), font=subtitle_font)

    left = 105
    right = 1450
    waveform_box = (left, 120, right, 360)
    spectrum_box = (left, 465, right, 705)
    heatmap_box = (left, 815, 1365, 1095)
    time_ticks = tuple((value, f"{value:g}") for value in (0.0, 0.5, 1.0, 1.5, 2.0))
    _draw_axes(
        draw,
        waveform_box,
        time_ticks,
        ((-1.0, "-1"), (-0.5, "-0.5"), (0.0, "0"), (0.5, "0.5"), (1.0, "1")),
        (0.0, 2.0),
        (spec.waveform_minimum, spec.waveform_maximum),
        "Time (s)",
        "Amplitude",
    )
    plot_columns = waveform_box[2] - waveform_box[0] + 1
    edges = np.linspace(0, values.size, plot_columns + 1, dtype=np.int64)
    for column in range(plot_columns):
        segment = values[edges[column] : edges[column + 1]]
        if segment.size:
            y_min = _map_value(
                float(np.min(segment)),
                spec.waveform_minimum,
                spec.waveform_maximum,
                waveform_box[3],
                waveform_box[1],
            )
            y_max = _map_value(
                float(np.max(segment)),
                spec.waveform_minimum,
                spec.waveform_maximum,
                waveform_box[3],
                waveform_box[1],
            )
            x = waveform_box[0] + column
            draw.line((x, y_min, x, y_max), fill=(38, 93, 171), width=1)

    inset_box = (1045, 145, 1425, 315)
    inset_samples = values[:320]
    inset_peak = float(np.max(np.abs(inset_samples)))
    inset_limit = max(0.05, math.ceil(inset_peak / 0.05) * 0.05)
    draw.rectangle(inset_box, fill=(255, 255, 255), outline=(30, 30, 30), width=2)
    inset_zero = _map_value(0.0, -inset_limit, inset_limit, inset_box[3], inset_box[1])
    draw.line(
        (inset_box[0], inset_zero, inset_box[2], inset_zero),
        fill=(215, 218, 221),
        width=1,
    )
    inset_points = [
        (
            _map_value(index, 0.0, 319.0, inset_box[0], inset_box[2]),
            _map_value(
                float(value),
                -inset_limit,
                inset_limit,
                inset_box[3],
                inset_box[1],
            ),
        )
        for index, value in enumerate(inset_samples)
    ]
    draw.line(inset_points, fill=(26, 72, 133), width=2, joint="curve")
    draw.text(
        (inset_box[0] + 8, inset_box[1] + 6),
        f"First 20 ms | y +/-{inset_limit:.2f}",
        fill=(30, 30, 30),
        font=_font(15),
    )

    _draw_axes(
        draw,
        spectrum_box,
        tuple((value, f"{value / 1000:g}") for value in (0, 2000, 4000, 6000, 8000)),
        tuple((value, f"{value:g}") for value in (-100, -50, 0, 30)),
        (0.0, 8_000.0),
        (spec.spectrum_minimum_db, spec.spectrum_maximum_db),
        "Frequency (kHz)",
        "Mean power (dB re 1)",
    )
    mean_power = np.mean(result.power_spectrogram, axis=0)
    mean_power_db = 10.0 * np.log10(np.maximum(mean_power, 1e-10))
    frequencies = np.fft.rfftfreq(1_024, d=1.0 / 16_000)
    spectrum_points = [
        (
            _map_value(float(frequency), 0.0, 8_000.0, spectrum_box[0], spectrum_box[2]),
            _map_value(
                float(power_db),
                spec.spectrum_minimum_db,
                spec.spectrum_maximum_db,
                spectrum_box[3],
                spectrum_box[1],
            ),
        )
        for frequency, power_db in zip(frequencies, mean_power_db, strict=True)
    ]
    draw.line(spectrum_points, fill=(192, 66, 58), width=3, joint="curve")

    mel_centers = _mel_center_frequencies(64, 0.0, 8_000.0)
    heatmap_y_ticks = tuple(
        (
            float(mel_centers[int(np.argmin(np.abs(mel_centers - value)))]),
            f"{value / 1000:g}",
        )
        for value in (0.0, 1_000.0, 2_000.0, 4_000.0, 8_000.0)
    )
    _draw_axes(
        draw,
        heatmap_box,
        time_ticks,
        heatmap_y_ticks,
        (0.0, 2.0),
        (float(mel_centers[0]), float(mel_centers[-1])),
        "Time (s)",
        "Mel center (kHz)",
    )
    normalized = (
        result.log_mel_db - spec.log_mel_minimum_db
    ) / (spec.log_mel_maximum_db - spec.log_mel_minimum_db)
    colors = _viridis_fixed(normalized.T[::-1])
    heatmap = Image.fromarray(colors, mode="RGB").resize(
        (heatmap_box[2] - heatmap_box[0] + 1, heatmap_box[3] - heatmap_box[1] + 1),
        resample=Image.Resampling.NEAREST,
    )
    image.paste(heatmap, (heatmap_box[0], heatmap_box[1]))
    draw.rectangle(heatmap_box, outline=(30, 30, 30), width=2)

    colorbar_box = (1405, heatmap_box[1], 1435, heatmap_box[3])
    gradient = np.linspace(1.0, 0.0, colorbar_box[3] - colorbar_box[1] + 1)[:, None]
    gradient_colors = _viridis_fixed(gradient)
    colorbar = Image.fromarray(gradient_colors, mode="RGB").resize(
        (colorbar_box[2] - colorbar_box[0] + 1, colorbar_box[3] - colorbar_box[1] + 1)
    )
    image.paste(colorbar, (colorbar_box[0], colorbar_box[1]))
    draw.rectangle(colorbar_box, outline=(30, 30, 30), width=2)
    label_font = _font(16)
    for value in (-100.0, -50.0, 0.0, 30.0):
        y = _map_value(
            value,
            spec.log_mel_minimum_db,
            spec.log_mel_maximum_db,
            colorbar_box[3],
            colorbar_box[1],
        )
        draw.line((colorbar_box[2], y, colorbar_box[2] + 6, y), fill=(30, 30, 30), width=2)
        draw.text((colorbar_box[2] + 9, y - 8), f"{value:g}", fill=(30, 30, 30), font=label_font)
    draw.text((1395, 785), "dB re 1", fill=(30, 30, 30), font=label_font)

    from io import BytesIO

    output = BytesIO()
    image.save(output, format="PNG", optimize=False, compress_level=9)
    return output.getvalue()


def _mel_center_frequencies(count: int, minimum_hz: float, maximum_hz: float) -> np.ndarray:
    mel_min = 2595.0 * math.log10(1.0 + minimum_hz / 700.0)
    mel_max = 2595.0 * math.log10(1.0 + maximum_hz / 700.0)
    mel_edges = np.linspace(mel_min, mel_max, count + 2)
    return 700.0 * (np.power(10.0, mel_edges[1:-1] / 2595.0) - 1.0)


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid4().hex}.tmp")
    try:
        temporary.write_bytes(payload)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_write_text(path: Path, payload: str) -> None:
    _atomic_write_bytes(path, payload.encode("utf-8"))


def _load_sources(
    spec: VisualSpec,
) -> tuple[
    tuple[dict[str, str], ...],
    Mapping[str, Mapping[str, object]],
    object,
    Mapping[str, object],
    Mapping[str, Mapping[str, str]],
    Mapping[str, object],
]:
    if np.__version__ != spec.numpy_version or NUMPY_VERSION != spec.numpy_version:
        raise ValueError("NumPy runtime differs from visual lock")
    if PILLOW_VERSION != spec.pillow_version:
        raise ValueError("Pillow runtime differs from visual lock")
    feature_metadata = json.loads(spec.feature_metadata_path.read_text(encoding="utf-8"))
    if feature_metadata.get("evidence_type") != "audio_feature_smoke_metadata":
        raise ValueError("Day 10 source is not Day 9 feature evidence")
    if feature_metadata["feature_csv"]["sha256"] != hashlib.sha256(
        spec.feature_csv_path.read_bytes()
    ).hexdigest():
        raise ValueError("Day 9 feature CSV differs from frozen hash")
    if feature_metadata["builder"]["config_sha256"] != sha256_text_lf(
        spec.feature_config_path
    ):
        raise ValueError("Day 9 feature configuration differs from evidence")
    feature_module = spec.repository_root / feature_metadata["builder"]["module_path"]
    if feature_metadata["builder"]["module_sha256"] != sha256_text_lf(feature_module):
        raise ValueError("Day 9 feature module differs from evidence")
    if any(
        feature_metadata["scope_guard"][field]
        for field in ("dataset_normalization_fitted", "model_trained", "final_test_accessed")
    ):
        raise ValueError("Day 9 source violates Day 10 protected scope")

    numeric_names = tuple(feature_metadata["feature_schema"]["numeric_feature_names"])
    with spec.feature_csv_path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != LINEAGE_COLUMNS + numeric_names:
            raise ValueError("Feature columns differ from Day 9 schema")
        feature_rows = tuple(reader)

    feature_spec = load_feature_spec(spec.feature_config_path, spec.repository_root)
    with feature_spec.window_manifest_csv_path.open(encoding="utf-8", newline="") as stream:
        windows = restore_window_manifest_types(csv.DictReader(stream))
    if feature_metadata["source"]["window_manifest_csv_sha256"] != hashlib.sha256(
        feature_spec.window_manifest_csv_path.read_bytes()
    ).hexdigest():
        raise ValueError("Day 8 window manifest differs from Day 9 provenance")
    window_by_id = {str(row["artifact_id"]): row for row in windows}
    if len(window_by_id) != len(windows):
        raise ValueError("Day 8 window manifest contains duplicate IDs")

    waveform_spec = load_waveform_spec(
        feature_spec.waveform_config_path, spec.repository_root
    )
    leakage_spec = load_leakage_spec(
        feature_spec.leakage_config_path, spec.repository_root
    )
    recording_rows, _, _ = load_and_validate_recordings(leakage_spec)
    recordings = recording_index(recording_rows)
    audit_metadata = json.loads(waveform_spec.audit_metadata_path.read_text(encoding="utf-8"))
    if audit_metadata["audit"]["csv_sha256"] != sha256_text_lf(
        waveform_spec.audit_csv_path
    ):
        raise ValueError("Audio audit differs from frozen provenance")
    with waveform_spec.audit_csv_path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != AUDIT_COLUMNS:
            raise ValueError("Audio audit columns differ from schema")
        audit_rows = tuple(reader)
    audit_by_id = {row["file_id"]: row for row in audit_rows}
    return (
        feature_rows,
        window_by_id,
        waveform_spec,
        recordings,
        audit_by_id,
        feature_metadata,
    )


def build_visual_sanity(
    spec: VisualSpec, config_path: Path
) -> tuple[tuple[VisualArtifact, ...], Mapping[str, object]]:
    """Render three selected real windows and one synthetic reference."""

    (
        feature_rows,
        window_by_id,
        waveform_spec,
        recordings,
        audit_by_id,
        feature_metadata,
    ) = _load_sources(spec)
    selected = select_section_median_rms_rows(feature_rows, spec)
    leakage_spec = load_leakage_spec(
        load_feature_spec(spec.feature_config_path, spec.repository_root).leakage_config_path,
        spec.repository_root,
    )
    guard = validate_derivative_records(
        leakage_spec,
        recordings,
        selected,
        operation="development_cache_write",
        protocol_family=STRICT_DG,
    )

    artifacts: list[VisualArtifact] = []
    selection_records: list[Mapping[str, object]] = []
    for row in selected:
        parent_window_id = str(row["parent_window_id"])
        if parent_window_id not in window_by_id:
            raise ValueError(f"Selected feature has unknown window: {parent_window_id}")
        window = window_by_id[parent_window_id]
        parent_file_id = str(window["parent_file_id"])
        recording = recordings[parent_file_id]
        waveform = decode_verified_waveform(
            waveform_spec, recording, audit_by_id[parent_file_id]
        )
        bounds = WindowBounds(
            window_index=int(window["window_index"]),
            start_sample=int(window["start_sample"]),
            end_sample=int(window["end_sample"]),
            actual_sample_count=int(window["actual_sample_count"]),
            padding_sample_count=int(window["padding_sample_count"]),
        )
        samples = np.asarray(extract_window_samples(waveform, bounds), dtype=np.float64)
        result = extract_window_features(
            samples, load_feature_spec(spec.feature_config_path, spec.repository_root)
        )
        for name, value in zip(result.feature_names, result.feature_vector, strict=True):
            if f"{value:.9f}" != str(row[name]):
                raise ValueError(f"Selected feature value drift: {name}")
        mean_power = np.mean(result.power_spectrogram, axis=0)
        frequency_bins = np.fft.rfftfreq(1_024, d=1.0 / 16_000)
        metrics = {
            "waveform_peak_absolute": round(float(np.max(np.abs(samples))), 9),
            "waveform_rms": round(float(np.sqrt(np.mean(samples * samples))), 9),
            "dominant_mean_spectrum_frequency_hz": round(
                float(frequency_bins[int(np.argmax(mean_power))]), 9
            ),
            "mean_spectral_centroid_hz": round(
                float(np.mean(result.frame_features["spectral_centroid_hz"])), 9
            ),
            "log_mel_minimum_db": round(float(np.min(result.log_mel_db)), 9),
            "log_mel_maximum_db": round(float(np.max(result.log_mel_db)), 9),
            "log_mel_below_scale_fraction": round(
                float(np.mean(result.log_mel_db < spec.log_mel_minimum_db)), 9
            ),
            "log_mel_above_scale_fraction": round(
                float(np.mean(result.log_mel_db > spec.log_mel_maximum_db)), 9
            ),
        }
        section = str(row["section"])
        output_path = spec.output_directory / f"section_{section}_median_rms.png"
        png = render_audio_sanity_png(
            samples,
            result,
            spec,
            title=f"Section {section} - median-RMS source-normal training window",
            subtitle=(
                f"window {parent_window_id[:22]}… | "
                f"RMS {metrics['waveform_rms']:.4f} | "
                f"dominant spectrum {metrics['dominant_mean_spectrum_frequency_hz']:.1f} Hz"
            ),
        )
        artifacts.append(
            VisualArtifact(
                artifact_kind="real_training_window_visual",
                output_path=output_path,
                png_bytes=png,
                parent_window_id=parent_window_id,
                parent_file_id=parent_file_id,
                section=section,
                metrics=metrics,
            )
        )
        selection_records.append(
            {
                "section": section,
                "candidate_count": sum(
                    1 for candidate in feature_rows if candidate["section"] == section
                ),
                "section_median_rms": float(row["section_median_rms"]),
                "selected_rms": float(row["rms_mean"]),
                "parent_window_id": parent_window_id,
                "parent_file_id": parent_file_id,
                "window_index": int(row["window_index"]),
                "start_sample": int(row["start_sample"]),
                "end_sample": int(row["end_sample"]),
                "inherited_split_role": row["inherited_split_role"],
                "domain": row["domain"],
                "condition_label": row["condition_label"],
            }
        )

    indices = np.arange(spec.synthetic_duration_samples, dtype=np.float64)
    synthetic_samples = spec.synthetic_amplitude * np.sin(
        2.0
        * np.pi
        * spec.synthetic_frequency_hz
        * indices
        / 16_000.0
    )
    feature_spec = load_feature_spec(spec.feature_config_path, spec.repository_root)
    synthetic_result = extract_window_features(synthetic_samples, feature_spec)
    synthetic_mean_power = np.mean(synthetic_result.power_spectrogram, axis=0)
    frequency_bins = np.fft.rfftfreq(1_024, d=1.0 / 16_000)
    synthetic_metrics = {
        "waveform_peak_absolute": round(float(np.max(np.abs(synthetic_samples))), 9),
        "waveform_rms": round(
            float(np.sqrt(np.mean(synthetic_samples * synthetic_samples))), 9
        ),
        "dominant_mean_spectrum_frequency_hz": round(
            float(frequency_bins[int(np.argmax(synthetic_mean_power))]), 9
        ),
        "mean_spectral_centroid_hz": round(
            float(np.mean(synthetic_result.frame_features["spectral_centroid_hz"])), 9
        ),
        "log_mel_minimum_db": round(float(np.min(synthetic_result.log_mel_db)), 9),
        "log_mel_maximum_db": round(float(np.max(synthetic_result.log_mel_db)), 9),
        "log_mel_below_scale_fraction": round(
            float(np.mean(synthetic_result.log_mel_db < spec.log_mel_minimum_db)), 9
        ),
        "log_mel_above_scale_fraction": round(
            float(np.mean(synthetic_result.log_mel_db > spec.log_mel_maximum_db)), 9
        ),
    }
    synthetic_path = spec.output_directory / "synthetic_1khz.png"
    artifacts.append(
        VisualArtifact(
            artifact_kind="synthetic_reference_visual",
            output_path=synthetic_path,
            png_bytes=render_audio_sanity_png(
                synthetic_samples,
                synthetic_result,
                spec,
                title="Synthetic reference - 1 kHz sine",
                subtitle=(
                    "Expected: +/-0.5 amplitude, 1 kHz spectral peak, "
                    "stationary narrow log-mel band"
                ),
            ),
            parent_window_id="synthetic-none",
            parent_file_id="synthetic-none",
            section="synthetic",
            metrics=synthetic_metrics,
        )
    )

    artifact_records = [
        {
            "artifact_kind": artifact.artifact_kind,
            "path": _portable_path(artifact.output_path, spec.repository_root),
            "sha256": hashlib.sha256(artifact.png_bytes).hexdigest(),
            "size_bytes": len(artifact.png_bytes),
            "width_pixels": spec.image_width,
            "height_pixels": spec.image_height,
            "parent_window_id": artifact.parent_window_id,
            "parent_file_id": artifact.parent_file_id,
            "section": artifact.section,
            "metrics": artifact.metrics,
        }
        for artifact in artifacts
    ]
    module_path = Path(__file__).resolve()
    metadata = {
        "schema_version": 1,
        "evidence_type": "audio_visual_sanity_metadata",
        "visual_config_id": spec.visual_config_id,
        "builder": {
            "builder_id": spec.builder_id,
            "config_path": _portable_path(config_path, spec.repository_root),
            "config_sha256": sha256_text_lf(config_path),
            "module_path": _portable_path(module_path, spec.repository_root),
            "module_sha256": sha256_text_lf(module_path),
            "command": "python scripts/generate_visual_sanity.py",
            "python_constraint": ">=3.12,<3.13",
            "runtime_dependencies": [
                f"numpy=={np.__version__}",
                f"Pillow=={PILLOW_VERSION}",
            ],
            "deterministic_runtime_timestamp_omitted": True,
        },
        "source": {
            "feature_config_path": _portable_path(
                spec.feature_config_path, spec.repository_root
            ),
            "feature_config_sha256": sha256_text_lf(spec.feature_config_path),
            "feature_csv_path": _portable_path(spec.feature_csv_path, spec.repository_root),
            "feature_csv_sha256": hashlib.sha256(spec.feature_csv_path.read_bytes()).hexdigest(),
            "feature_metadata_path": _portable_path(
                spec.feature_metadata_path, spec.repository_root
            ),
            "feature_metadata_sha256": sha256_text_lf(spec.feature_metadata_path),
            "day8_window_csv_sha256": feature_metadata["source"][
                "window_manifest_csv_sha256"
            ],
        },
        "selection": {
            "method": spec.selection_method,
            "tie_breaker": "parent_window_id_ascending",
            "eligible_feature_row_count": len(feature_rows),
            "selected_real_window_count": len(selected),
            "records": selection_records,
        },
        "day7_derivative_guard": guard,
        "plot_policy": {
            "format": "PNG",
            "dimensions_pixels": [spec.image_width, spec.image_height],
            "panels": ["waveform", "mean_power_spectrum", "log_mel_spectrogram"],
            "waveform_range": [spec.waveform_minimum, spec.waveform_maximum],
            "spectrum_db_range": [spec.spectrum_minimum_db, spec.spectrum_maximum_db],
            "log_mel_db_range": [spec.log_mel_minimum_db, spec.log_mel_maximum_db],
            "color_map": "viridis_fixed_v1",
            "heatmap_interpolation": "nearest",
        },
        "artifacts": artifact_records,
        "observed_summary": {
            "artifact_count": len(artifacts),
            "real_artifact_count": sum(
                artifact.artifact_kind == "real_training_window_visual"
                for artifact in artifacts
            ),
            "synthetic_artifact_count": sum(
                artifact.artifact_kind == "synthetic_reference_visual"
                for artifact in artifacts
            ),
            "section_counts": dict(
                sorted(
                    Counter(
                        artifact.section
                        for artifact in artifacts
                        if artifact.section != "synthetic"
                    ).items()
                )
            ),
            "non_finite_metric_count": sum(
                not math.isfinite(value)
                for artifact in artifacts
                for value in artifact.metrics.values()
            ),
        },
        "human_inspection": {
            "status": "recorded_separately_after_render",
            "review_path": "docs/day10_review.md",
            "generator_does_not_self_certify_visual_correctness": True,
        },
        "known_limitations": [
            "selection covers one median-RMS source-normal smoke window per section",
            "plots are diagnostic evidence, not publication figures or performance results",
            "fixed display ranges may saturate values and clipping fractions are recorded",
            "benchmark-derived PNGs remain ignored local outputs and are not redistributed",
        ],
        "scope_guard": {
            "approved_training_smoke_only": True,
            "real_windows_visualized": len(selected),
            "waveforms_cached": False,
            "log_mel_matrices_cached": False,
            "dataset_normalization_fitted": False,
            "augmentation_performed": False,
            "anomaly_scores_calculated": False,
            "threshold_fitted": False,
            "model_trained": False,
            "target_adaptation_accessed": False,
            "final_test_accessed": False,
        },
    }
    return tuple(artifacts), metadata


def write_visual_sanity(
    spec: VisualSpec, config_path: Path
) -> Mapping[str, object]:
    """Publish ignored diagnostic PNGs and portable generation metadata."""

    artifacts, metadata = build_visual_sanity(spec, config_path)
    for artifact in artifacts:
        _atomic_write_bytes(artifact.output_path, artifact.png_bytes)
    _atomic_write_text(
        spec.metadata_path, json.dumps(metadata, indent=2, sort_keys=True) + "\n"
    )
    return metadata
