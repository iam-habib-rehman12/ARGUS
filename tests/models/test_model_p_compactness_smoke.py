"""Generated checks for the loss-only Model P training hook and its role boundary."""

from dataclasses import replace
from pathlib import Path
import sys

import pytest
import torch

from argus.models import compact_cnn_development as trainer

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import run_model_p_compactness_smoke as smoke


@pytest.fixture(scope="module")
def fixture():
    spec = smoke.load_training_parity_spec(smoke.ROOT / smoke.FIXTURE, smoke.ROOT).comparison
    return spec.contract, smoke.generate_comparison_fixtures(spec)


def test_treatment_has_same_initial_encoder_batches_and_targets(fixture, monkeypatch):
    contract, cohorts = fixture
    contract = replace(contract, model=replace(contract.model, batch_size=4, fixed_epochs=2))
    build_encoder = trainer.CompactSectionEncoder
    trace = []

    def create(spec):
        model = build_encoder(spec)
        states = {key: value.clone() for key, value in model.state_dict().items()}
        batches = []
        model.register_forward_pre_hook(lambda module, args: batches.append(args[0].clone()) if module.training else None)
        trace.append((states, batches))
        return model

    original_ce = torch.nn.functional.cross_entropy
    control_targets, treatment_targets = [], []

    def collect_target(logits, labels, *args, **kwargs):
        (control_targets if len(trace) == 1 else treatment_targets).append(labels.clone())
        return original_ce(logits, labels, *args, **kwargs)

    monkeypatch.setattr(trainer, "CompactSectionEncoder", create)
    monkeypatch.setattr(torch.nn.functional, "cross_entropy", collect_target)
    result = smoke.train_generated_pair(contract, cohorts, smoke.PAIRED_SEEDS[0], 0.05)
    control, treatment = trace
    assert all(torch.equal(control[0][key], treatment[0][key]) for key in control[0])
    assert len(control[1]) == len(treatment[1]) == len(control_targets) == len(treatment_targets) == 8
    assert all(torch.equal(left, right) for left, right in zip(control[1], treatment[1], strict=True))
    assert all(torch.equal(left, right) for left, right in zip(control_targets, treatment_targets, strict=True))
    assert result["centers_before_sha256"] != result["centers_after_sha256"]
    assert result["arms"][0]["model_sha256"] != result["arms"][1]["model_sha256"]
    assert [arm["selection_recordings"] for arm in result["arms"]] == [6, 6]


@pytest.mark.parametrize("role", ["normal_validation_source", "reserved_target_adaptation_normal",
                                  "final_source_test", "final_target_test"])
def test_protected_role_is_rejected_before_normalizer_or_training(fixture, monkeypatch, role):
    contract, cohorts = fixture
    wrong = replace(cohorts.training, rows=tuple({**row, "inherited_split_role": role} for row in cohorts.training.rows))

    def forbidden(*args, **kwargs):
        pytest.fail("A protected role reached the fitting code")

    monkeypatch.setattr(smoke, "fit_spectral_standardizer", forbidden)
    monkeypatch.setattr(smoke, "train_streaming_compact_cnn", forbidden)
    with pytest.raises(ValueError, match="training cohort"):
        smoke.train_generated_pair(contract, replace(cohorts, training=wrong), smoke.PAIRED_SEEDS[0], 0.05)


def test_compactness_cannot_be_combined_with_augmentation_provider():
    with pytest.raises(ValueError, match="cannot use an epoch feature provider"):
        trainer.train_streaming_compact_cnn(None, None, None, None, None,
            compactness_objective=smoke.SectionCenterCompactnessLoss(), epoch_training_features=lambda epoch: None)


def test_non_generated_parents_are_rejected_before_feature_validation(fixture, monkeypatch):
    contract, cohorts = fixture
    other = replace(cohorts.training, parent_ids=frozenset({"non-generated-recording"}))

    def forbidden(*args, **kwargs):
        pytest.fail("A non-generated parent reached feature validation")

    monkeypatch.setattr(smoke, "validate_comparison_cohorts", forbidden)
    with pytest.raises(ValueError, match="generated parent identities only"):
        smoke.train_generated_pair(contract, replace(cohorts, training=other), smoke.PAIRED_SEEDS[0], 0.05)
