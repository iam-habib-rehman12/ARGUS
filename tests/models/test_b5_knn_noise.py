"""Exercise the complete frozen noise ladder on generated waveform buffers."""

from collections import Counter
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import sys

import pytest

from argus.governance.matched_reference_admitted_packages import NoiseParent
from argus.governance.matched_reference_input_projection import EVAL_NOISE_ROLE, TRAIN_NOISE_ROLE
from argus.models import matched_reference_augmentation as bridge
from argus.models import matched_reference_fit_runner as fit
from argus.models.matched_reference_frozen_selection import catalog_sha256, logmel_policy_sha256, score_frozen_selection
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from b5_knn_noise_comparison import _assert_clean_replay, run_comparison
from launch_b5_knn_noise import execute
from prepare_b5_cosine_5nn import generated_panel

@pytest.fixture(scope="module")
def archived_panel(tmp_path_factory):
    generated = bridge.load_augmentation_bridge_spec(
        ROOT / "configs/experiments/b5_matched_reference_augmentation_bridge_v1.toml", ROOT,
    )
    contract, features = generated.comparison.contract, generated.features
    packages, _, machine = generated_panel()
    noise_fixture = bridge.generate_waveform_fixtures()
    noise = {}
    parents = []
    for item in (noise_fixture.training_noise, noise_fixture.reserved_noise):
        identity = item.identity
        parents.append(NoiseParent(
            identity.noise_id, f"generated/{identity.assigned_role}.wav", identity.file_sha256,
            sha256(identity.archive_group_id.encode()).hexdigest(), identity.assigned_role, True,
            identity.total_samples, len(item.wav_bytes),
        ))
        noise[identity.noise_id] = item.wav_bytes
    packages = replace(packages, noise_parents=tuple(parents))
    binding = {"input_kind": "generated", "catalog_sha256": catalog_sha256(packages),
               "logmel_policy_sha256": logmel_policy_sha256(features)}
    destination = tmp_path_factory.mktemp("b5-knn-noise") / "frozen"
    reader = lambda parent: machine[parent.identity.file_id]
    noise_reader = lambda parent: noise[parent.file_id]
    fit_receipt = fit.run_paired_fit(contract, features, packages, read_machine=reader,
        read_training_noise=noise_reader, destination=destination, binding=binding)
    state_args = {"freeze_sha256": fit_receipt["freeze_sha256"], "expected_binding": binding}
    states = fit.verify_paired_freeze(contract, destination, **state_args)
    archive = score_frozen_selection(contract, features, packages, freeze_directory=destination,
        read_selection=reader, read_reserved_noise=noise_reader, **state_args)
    freeze = json.loads((destination / fit.FREEZE_NAME).read_bytes())
    return (contract, features, packages, states, archive, freeze), reader, noise_reader


def test_generated_full_noise_comparison(archived_panel):
    args, read_machine, read_noise = archived_panel
    opened = Counter()
    seen = set()

    def machine(parent):
        key = parent.identity.file_id
        assert key not in seen
        seen.add(key)
        opened[parent.identity.split_role] += 1
        return read_machine(parent)

    def noise(parent):
        assert parent.pool_role == EVAL_NOISE_ROLE
        assert parent.file_id not in seen
        seen.add(parent.file_id)
        opened[parent.pool_role] += 1
        return read_noise(parent)

    report = run_comparison(*args, read_machine=machine, read_noise=noise)
    assert opened == {fit.TRAIN_ROLE: 18, fit.CALIBRATION_ROLE: 6, fit.SELECTION_ROLE: 6, EVAL_NOISE_ROLE: 1}
    assert opened[TRAIN_NOISE_ROLE] == 0
    assert len(report["thresholds"]) == 6
    assert len(report["summary"]["metric_cells"]) == 90
    assert len(report["recording_scores"]) == 180
    reference = args[4]["recording_scores"]
    fields = ("parent_file_id", "view_features_sha256", "view_lineage_sha256", "noise_crop")
    assert [tuple(row.get(key) for key in fields) for row in report["recording_scores"]] == [
        tuple(row.get(key) for key in fields) for row in reference]
    assert set(report["by_condition"]) == {"cosine_5nn", "archived_mahalanobis"}
    assert len(report["by_condition"]["cosine_5nn"]) == 6
    arms = report["by_condition"]["cosine_5nn"]["noisy_mean"]
    assert report["augmentation_deltas"]["cosine_5nn"]["noisy_mean"]["recall"] == (
        arms["treatment"]["recall"] - arms["control"]["recall"])


def test_clean_replay_requires_the_old_threshold_and_recording_scores():
    row = {"record_id": "synthetic:clean", "parent_file_sha256": "a" * 64, "score": 0.3}
    threshold = {"threshold": 0.1}
    saved = {"threshold": threshold, "recording_scores": [row]}
    _assert_clean_replay(saved, [row], threshold)
    with pytest.raises(ValueError, match="threshold did not reproduce"):
        _assert_clean_replay(saved, [row], {"threshold": 0.2})
    with pytest.raises(ValueError, match="recording score did not reproduce"):
        _assert_clean_replay(saved, [{**row, "score": 0.2}], threshold)


def test_tampered_crop_fails_before_waveform_reads(archived_panel):
    args, _, _ = archived_panel
    archive = {**args[4], "recording_scores": [dict(row) for row in args[4]["recording_scores"]]}
    for row in archive["recording_scores"]:
        if row.get("noise_crop"):
            row["noise_crop"] = {**row["noise_crop"], "start_sample": -1}

    def forbidden(_):
        pytest.fail("Tampered archive reached a waveform reader")

    with pytest.raises(ValueError, match="Planned noise crop differs"):
        run_comparison(*args[:4], archive, args[5], read_machine=forbidden, read_noise=forbidden)


def test_missing_approval_stops_before_any_admission_or_output(tmp_path, monkeypatch):
    def forbidden(_):
        pytest.fail("Missing approval reached admission")

    monkeypatch.setattr("launch_b5_knn_noise.inspect_closed_admission", forbidden)
    with pytest.raises(PermissionError, match="new approval"):
        execute(tmp_path, ({"scope": {}}, *([None] * 7)))
    assert not (tmp_path / "outputs").exists()
