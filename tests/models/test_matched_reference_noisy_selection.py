"""Generated WAVs, tiny encoder spies and a configured B5 integration witness."""

from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
from types import MappingProxyType
from unittest.mock import patch

import numpy as np
import pytest
import torch
from torch import nn

from argus.models import matched_reference_augmentation as bridge
from argus.models import matched_reference_noisy_selection as noisy
from argus.models.matched_reference_comparison import compare_matched_reference_cohorts

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/experiments/b5_generated_noisy_selection_v1.toml"


class EncoderSpy(nn.Module):
    def __init__(self):
        super().__init__()
        self.offset = nn.Parameter(torch.zeros(128))
        self.inputs = []
        self.grad_modes = []

    def forward(self, values):
        self.inputs.append(values.detach().clone())
        self.grad_modes.append(torch.is_grad_enabled())
        return torch.zeros((len(values), 3)), values.mean(dim=(1, 2, 3))[:, None] + self.offset


@pytest.fixture(scope="module")
def generated():
    spec = noisy.load_noisy_selection_spec(CONFIG, ROOT)
    fixtures = bridge.generate_waveform_fixtures()
    cohorts, waveforms, noise = bridge.prepare_waveform_cohorts(spec.bridge, fixtures)
    views = noisy.prepare_generated_selection_views(spec, cohorts, fixtures, waveforms)
    return spec, fixtures, cohorts, waveforms, noise, views


def frozen(generated):
    spec, _, cohorts, _, _, _ = generated
    comparison = compare_matched_reference_cohorts(spec.bridge.comparison.contract, cohorts, EncoderSpy(), EncoderSpy())
    return noisy.freeze_selection_state(comparison)


def test_five_views_preserve_parent_bounds_snr_and_fixed_noise_excerpt(generated):
    spec, _, cohorts, _, _, views = generated
    assert [view.condition for view in views] == list(noisy.CONDITIONS)
    assert np.array_equal(views[0].features, cohorts.selection.features)
    for view in views:
        assert view.features.shape == (30, 198, 64)
        assert not view.features.flags.writeable
        assert len(view.parent_mixtures) == 6
        noisy.check_selection_view(spec.bridge.comparison.contract, view)
    for index in range(6):
        starts = {view.parent_mixtures[index]["noise_start_sample"] for view in views[1:]}
        assert len(starts) == 1
        for view in views[1:]:
            mix = view.parent_mixtures[index]
            assert mix["noise_inherited_role"] == "augmentation_noise_eval_only"
            assert mix["noise_end_sample"] - mix["noise_start_sample"] == 160000
            assert mix["absolute_snr_error_db"] <= 1e-5
            assert mix["peak_after_mix"] <= 0.99


def test_noise_id_hash_and_archive_overlap_stop_before_decoding(generated):
    spec, fixtures, cohorts, waveforms, _, _ = generated
    for field in ("noise_id", "file_sha256", "archive_group_id"):
        changed = replace(fixtures.reserved_noise, identity=replace(fixtures.reserved_noise.identity,
                          **{field: getattr(fixtures.training_noise.identity, field)}))
        with patch.object(bridge, "_decode", side_effect=AssertionError("Decoded before isolation")), pytest.raises(ValueError):
            noisy.prepare_generated_selection_views(spec, cohorts, replace(fixtures, reserved_noise=changed), waveforms)


def test_noise_audit_records_parent_isolation_and_rejects_changed_bytes(generated):
    fixtures = generated[1]
    receipt = noisy.audit_generated_noise_lineage(fixtures)
    assert receipt["stage"] == "before_windowing_and_model_training"
    assert receipt["parent_id_overlap_count"] == receipt["parent_hash_overlap_count"] == receipt["archive_overlap_count"] == 0
    changed = replace(fixtures.reserved_noise, wav_bytes=fixtures.reserved_noise.wav_bytes + b"synthetic corruption")
    with pytest.raises(ValueError, match="bytes differ"):
        noisy.audit_generated_noise_lineage(replace(fixtures, reserved_noise=changed))


def test_audit_runs_before_any_training(generated):
    calls = []
    original = noisy.audit_generated_noise_lineage
    def audit(fixtures):
        result = original(fixtures)
        calls.append("audited")
        return result
    def train(*args, **kwargs):
        assert calls and calls[0] == "audited"
        raise RuntimeError("stop generated witness after pretraining audit")
    with patch.object(noisy, "audit_generated_noise_lineage", audit), patch.object(bridge, "train_generated_pair", train), \
            pytest.raises(RuntimeError, match="pretraining audit"):
        noisy.run_generated_noisy_selection(generated[0])


@pytest.mark.parametrize("role", ["normal_validation_source", "reserved_target_adaptation_normal", "final_source_test", "final_target_test"])
def test_protected_selection_parent_stops_before_decode(generated, role):
    spec, fixtures, cohorts, waveforms, _, _ = generated
    parents = list(fixtures.cohorts["selection"])
    parents[0] = replace(parents[0], identity=replace(parents[0].identity, split_role=role))
    changed = replace(fixtures, cohorts=MappingProxyType({**fixtures.cohorts, "selection": tuple(parents)}))
    with patch.object(bridge, "_decode", side_effect=AssertionError("Protected data decoded")), pytest.raises(ValueError):
        noisy.prepare_generated_selection_views(spec, cohorts, changed, waveforms)


def test_scoring_uses_identical_views_own_frozen_states_and_no_refitting(generated):
    state = frozen(generated)
    _, _, _, _, _, views = generated
    thresholds = [row["threshold"] for row in state.comparison.thresholds]
    for arm in state.comparison.pair.arms:
        arm.model.inputs.clear()
        arm.model.grad_modes.clear()
    with patch("argus.models.matched_reference_b5.fit_section_references", side_effect=AssertionError("Reference refit")), \
         patch("argus.models.matched_reference_b5.fit_conservative_normal_threshold", side_effect=AssertionError("Threshold refit")), \
         patch("argus.models.matched_reference_b5.fit_spectral_standardizer", side_effect=AssertionError("Normalizer refit")):
        rows = [row for view in views for row in noisy.score_selection_view(state, view, noisy.SEEDS[0])]
    assert len(rows) == 60
    for arm_index, arm in enumerate(state.comparison.pair.arms):
        assert {row["threshold"] for row in rows if row["arm_id"] == arm.arm_id} == {thresholds[arm_index]}
        assert not any(arm.model.grad_modes)
    assert all(torch.equal(left, right) for left, right in zip(state.comparison.pair.arms[0].model.inputs,
                                                              state.comparison.pair.arms[1].model.inputs))
    assert all(row["reference_input_condition"] == "clean" for row in rows)


def test_feature_and_mixture_mutations_are_rejected(generated):
    state = frozen(generated)
    view = generated[-1][1]
    changed = view.features.copy()
    changed.flat[0] += 1
    with pytest.raises(ValueError, match="feature snapshot"):
        noisy.score_selection_view(state, replace(view, features=changed), noisy.SEEDS[0])
    mixtures = [dict(row) for row in view.parent_mixtures]
    mixtures[0]["noise_end_sample"] = 999999
    # Even a newly hashed caller-supplied lineage cannot make out-of-parent bounds valid.
    changed = replace(view, parent_mixtures=tuple(mixtures),
                      lineage_sha256=noisy._view_lineage(view.condition, view.selection, mixtures))
    with pytest.raises(ValueError, match="lineage, bounds or SNR"):
        noisy.score_selection_view(state, changed, noisy.SEEDS[0])


def test_changed_model_or_threshold_cannot_enter_selection(generated):
    view = generated[-1][1]
    state = frozen(generated)
    with torch.no_grad():
        state.comparison.pair.arms[0].model.offset.add_(1)
    with pytest.raises(ValueError, match="state changed"):
        noisy.score_selection_view(state, view, noisy.SEEDS[0])
    state = frozen(generated)
    changed = ({**state.comparison.thresholds[0], "threshold": 123.0}, state.comparison.thresholds[1])
    state = replace(state, comparison=replace(state.comparison, thresholds=changed))
    with pytest.raises(ValueError, match="threshold changed"):
        noisy.score_selection_view(state, view, noisy.SEEDS[0])


def test_runtime_settings_restore_on_scoring_failure(generated):
    state, view = frozen(generated), generated[-1][1]
    previous = (torch.get_num_threads(), torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled())
    with patch.object(noisy, "score_known_sections", side_effect=RuntimeError("generated scoring failure")), \
            pytest.raises(RuntimeError):
        noisy.score_selection_view(state, view, noisy.SEEDS[0])
    assert previous == (torch.get_num_threads(), torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled())


def test_config_and_cli_reject_real_data_inputs(tmp_path):
    text = CONFIG.read_text(encoding="utf-8")
    for old, new in (("real_data_execution_enabled = false", "real_data_execution_enabled = true"),
                     ("refit_at_evaluation = false", "refit_at_evaluation = true")):
        path = tmp_path / "invalid.toml"
        path.write_text(text.replace(old, new), encoding="utf-8")
        with pytest.raises(ValueError):
            noisy.load_noisy_selection_spec(path, ROOT)
    with patch.object(Path, "read_bytes", side_effect=AssertionError("Read protected config")), pytest.raises(ValueError):
        noisy.load_noisy_selection_spec(ROOT / "data/forbidden.toml", ROOT)
    process = subprocess.run([sys.executable, "-B", str(ROOT / "scripts/run_matched_reference_noisy_selection_smoke.py"),
                              "--dataset", "forbidden.fixture"], capture_output=True, text=True)
    assert process.returncode == 2


def test_full_configured_b5_grid_and_cli_repeat_without_global_rng_changes(generated):
    spec = generated[0]
    rng = torch.random.get_rng_state().clone()
    receipt = noisy.run_generated_noisy_selection(spec)
    assert torch.equal(rng, torch.random.get_rng_state())
    assert len(receipt["selection_recording_scores"]) == 180
    assert len(receipt["summary"]["metric_cells"]) == 90
    assert receipt["scope"]["real_data_execution_enabled"] is False
    assert receipt["summary"]["scientific_acceptance_evaluated"] is False
    assert receipt["noise_dependence"]["reused_across_recordings_conditions_seeds"] is True
    process = subprocess.run([sys.executable, "-B", str(ROOT / "scripts/run_matched_reference_noisy_selection_smoke.py")],
                              capture_output=True, text=True, timeout=180)
    assert process.returncode == 0, process.stderr
    assert receipt == json.loads(process.stdout)
