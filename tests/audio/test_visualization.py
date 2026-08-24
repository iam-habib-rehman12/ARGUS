"""Synthetic, selection, determinism, and scope tests for Day 10 plots."""

from __future__ import annotations

from io import BytesIO
import hashlib
from pathlib import Path
import sys
import tempfile
import unittest
import warnings

import numpy as np
from PIL import Image, __version__ as pillow_version


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from argus.audio.visualization import (  # noqa: E402
    VISUAL_PILLOW_VERSION,
    load_visual_spec,
    render_audio_sanity_png,
    select_section_median_rms_rows,
)
from argus.features.logmel import (  # noqa: E402
    extract_window_features,
    load_feature_spec,
)


CONFIG_PATH = (
    PROJECT_ROOT / "configs/preprocessing/mimii_due_pump_visual_v1.toml"
)
FEATURE_CONFIG_PATH = (
    PROJECT_ROOT / "configs/preprocessing/mimii_due_pump_features_v1.toml"
)


class AudioVisualizationTest(unittest.TestCase):
    """Verify visual evidence without loading benchmark audio."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.spec = load_visual_spec(CONFIG_PATH, PROJECT_ROOT)
        cls.feature_spec = load_feature_spec(FEATURE_CONFIG_PATH, PROJECT_ROOT)

    def _changed_config(self, old: str, new: str) -> None:
        payload = CONFIG_PATH.read_text(encoding="utf-8").replace(old, new)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "changed.toml"
            path.write_text(payload, encoding="utf-8")
            load_visual_spec(path, PROJECT_ROOT)

    def _sine(self) -> np.ndarray:
        indices = np.arange(32_000, dtype=np.float64)
        return 0.5 * np.sin(2.0 * np.pi * 1_000.0 * indices / 16_000.0)

    def test_reviewed_runtime_selection_and_axes_are_exact(self) -> None:
        self.assertEqual(np.__version__, "2.3.5")
        self.assertEqual(pillow_version, VISUAL_PILLOW_VERSION)
        self.assertEqual(self.spec.sections, ("00", "01", "02"))
        self.assertEqual(self.spec.selection_method, "closest_to_section_median_rms")
        self.assertEqual(self.spec.image_width, 1_600)
        self.assertEqual(self.spec.image_height, 1_200)
        self.assertEqual(self.spec.log_mel_minimum_db, -100.0)
        self.assertEqual(self.spec.log_mel_maximum_db, 30.0)

    def test_configuration_rejects_final_model_and_plot_drift(self) -> None:
        changes = (
            ("access_final_test = false", "access_final_test = true", "scope violation"),
            ("train_model = false", "train_model = true", "scope violation"),
            (
                "fit_dataset_normalization = false",
                "fit_dataset_normalization = true",
                "scope violation",
            ),
            ("width_pixels = 1600", "width_pixels = 800", "plot convention"),
            (
                'method = "closest_to_section_median_rms"',
                'method = "highest_rms"',
                "selection convention",
            ),
        )
        for old, new, message in changes:
            with self.subTest(change=new):
                with self.assertRaisesRegex(ValueError, message):
                    self._changed_config(old, new)

    def test_section_selection_is_median_nearest_with_stable_tie_break(self) -> None:
        rows = []
        for section in self.spec.sections:
            for window_id, rms in (("window-b", 0.1), ("window-a", 0.3), ("window-c", 0.5), ("window-d", 0.7)):
                rows.append(
                    {
                        "section": section,
                        "inherited_split_role": "model_train_source_normal",
                        "domain": "source",
                        "condition_label": "normal",
                        "parent_window_id": f"{section}-{window_id}",
                        "rms_mean": str(rms),
                    }
                )
        selected = select_section_median_rms_rows(rows, self.spec)
        self.assertEqual([row["section"] for row in selected], ["00", "01", "02"])
        self.assertEqual([row["parent_window_id"] for row in selected], ["00-window-a", "01-window-a", "02-window-a"])
        self.assertTrue(all(float(row["section_median_rms"]) == 0.4 for row in selected))

    def test_ineligible_or_nonfinite_selection_rows_fail_closed(self) -> None:
        final_rows = [
            {
                "section": section,
                "inherited_split_role": "final_source_test",
                "domain": "source",
                "condition_label": "normal",
                "parent_window_id": f"final-{section}",
                "rms_mean": "0.1",
            }
            for section in self.spec.sections
        ]
        with self.assertRaisesRegex(ValueError, "No eligible"):
            select_section_median_rms_rows(final_rows, self.spec)
        contaminated = [dict(final_rows[0], inherited_split_role="model_train_source_normal", rms_mean="nan")]
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            select_section_median_rms_rows(contaminated, self.spec)

    def test_png_render_is_deterministic_legible_and_frozen(self) -> None:
        samples = self._sine()
        result = extract_window_features(samples, self.feature_spec)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            first = render_audio_sanity_png(
                samples,
                result,
                self.spec,
                title="Synthetic reference - 1 kHz sine",
                subtitle="Known-answer fixture",
            )
            second = render_audio_sanity_png(
                samples.copy(),
                result,
                self.spec,
                title="Synthetic reference - 1 kHz sine",
                subtitle="Known-answer fixture",
            )
        self.assertEqual(first, second)
        self.assertEqual(
            hashlib.sha256(first).hexdigest(),
            "d5d41ff3e4af45e63fdd8aea901a9d99e58f598bb4ea557b8ef5ac61b50b7807",
        )
        decoded = Image.open(BytesIO(first))
        self.assertEqual(decoded.format, "PNG")
        self.assertEqual(decoded.mode, "RGB")
        self.assertEqual(decoded.size, (1_600, 1_200))
        colors = decoded.resize((160, 120)).getcolors(maxcolors=160 * 120)
        self.assertIsNotNone(colors)
        self.assertGreater(len(colors or ()), 100)

    def test_renderer_rejects_wrong_shape_or_nonfinite_samples(self) -> None:
        samples = self._sine()
        result = extract_window_features(samples, self.feature_spec)
        with self.assertRaisesRegex(ValueError, "32,000"):
            render_audio_sanity_png(
                samples[:-1], result, self.spec, title="bad", subtitle="bad"
            )
        contaminated = samples.copy()
        contaminated[0] = np.inf
        with self.assertRaisesRegex(ValueError, "non-finite"):
            render_audio_sanity_png(
                contaminated, result, self.spec, title="bad", subtitle="bad"
            )


if __name__ == "__main__":
    unittest.main()
