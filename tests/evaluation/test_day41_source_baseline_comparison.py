"""Exercise the frozen cross-method comparison guards with generated score rows."""

import hashlib
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import compare_day41_source_baselines as comparison


CONFIG = {"section_ids": ["00"], "expected_per_section_label": 1, "windows_per_recording": 5,
          "max_fpr": 0.1, "calibration_normal_count": 2, "calibration_record_ids_sha256": "a" * 64}


def row(identifier, label, score):
    return {"record_id": identifier, "domain": "source", "split_role": comparison.SELECTION,
            "section": "00", "label": label, "condition_label": "anomaly" if label else "normal",
            "window_count": 5, "parent_file_sha256": "b" * 64, "score": score}


def test_historical_id_only_matches_without_claiming_byte_identity():
    reference, legacy = {}, {}
    for item in (row("normal", 0, 0.2), row("anomaly", 1, 0.8)):
        comparison.add_recording(reference, item, CONFIG, has_parent_hashes=True)
        comparison.add_recording(legacy, item, CONFIG, has_parent_hashes=False)
    comparison.verify_same_panel(legacy, reference, CONFIG, has_parent_hashes=False)
    assert comparison.section_metrics(legacy, 0.8, CONFIG)["00"] == {
        "roc_auc": 1.0, "standardized_pauc_at_0_1": 1.0, "false_positive_rate": 0., "recall": 1.,
    }
    with pytest.raises(ValueError, match="identity differs"):
        comparison.verify_same_panel(legacy, reference, CONFIG, has_parent_hashes=True)
    with pytest.raises(ValueError, match="membership differs"):
        comparison.verify_same_panel({}, reference, CONFIG, has_parent_hashes=False)


@pytest.mark.parametrize("change", [
    {"split_role": "final_target_test"}, {"domain": "target"}, {"label": 0},
    {"window_count": 4}, {"score": float("nan")}, {"parent_file_sha256": "x"},
])
def test_ineligible_score_is_rejected(change):
    with pytest.raises(ValueError, match="ineligible source-selection"):
        comparison.add_recording({}, {**row("anomaly", 1, 0.7), **change}, CONFIG, has_parent_hashes=True)


def test_threshold_checks_normal_calibration_membership_and_inclusive_rule():
    record = {"threshold": 0.7, "calibration_record_count": 2, "input_role_counts": {comparison.CALIBRATION: 2},
              "input_record_ids_sha256": "a" * 64, "maximum_normal_false_positive_rate": 0.1,
              "method": "conservative_empirical_normal_fpr", "comparison": "score_greater_than_or_equal",
              "final_test_accessed": False}
    assert comparison.verified_threshold(record, CONFIG) == 0.7
    for changed in ({"input_record_ids_sha256": "b" * 64}, {"comparison": "gt"}, {"final_test_accessed": True}):
        with pytest.raises(ValueError, match="not comparable"):
            comparison.verified_threshold({**record, **changed}, CONFIG)


def test_archive_binding_rejects_tampering_and_data_paths(tmp_path):
    root = tmp_path.resolve()
    allowed = root / "results/baselines/fixture.csv"
    allowed.parent.mkdir(parents=True)
    allowed.write_bytes(b"generated")
    digest = hashlib.sha256(b"generated").hexdigest()
    assert comparison.pinned_bytes(root, ["results/baselines/fixture.csv", digest]) == b"generated"
    with pytest.raises(ValueError, match="SHA-256 differs"):
        comparison.pinned_bytes(root, ["results/baselines/fixture.csv", "a" * 64])
    with pytest.raises(ValueError, match="Unsafe"):
        comparison.pinned_bytes(root, ["data/raw/fixture.csv", digest])
