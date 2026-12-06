"""The PANNs optimizer admits only normal source-training activations."""

from pathlib import Path

import pytest
import torch

from argus.data.leakage import RecordingIdentity, load_leakage_spec
from argus.models.panns_section_adaptation import SectionAdaptationSpec, fit_embedding_layer, layer_sha256


def test_fit_changes_only_the_cloned_pretrained_parameters():
    root = Path(__file__).resolve().parents[2]
    policy = load_leakage_spec(root / "configs/leakage/mimii_due_pump_development_v2.toml", root)
    parents = {}
    for section in ("00", "01", "02"):
        file_id = f"synthetic:{section}"
        parents[file_id] = RecordingIdentity(file_id, file_id, "a" * 64, section, "source", "synthetic",
                                             "synthetic", "normal", file_id, "none", "model_train_source_normal", "fit")
    layer = torch.nn.Linear(3, 3).requires_grad_(False)
    with torch.no_grad():
        layer.weight.copy_(torch.eye(3) + 0.25)
        layer.bias.zero_()
    features = torch.eye(3) + 0.1
    initial = layer_sha256(layer)
    trained, receipt = fit_embedding_layer(layer, features, tuple(parents), parents, policy,
                                           SectionAdaptationSpec(7, 3, 3, 0.001, 5.0, 1.0))
    assert layer_sha256(layer) == initial != layer_sha256(trained)
    assert receipt["objective_by_epoch"][-1] < receipt["objective_by_epoch"][0]
    assert not trained.training and all(not parameter.requires_grad for parameter in trained.parameters())


@pytest.mark.parametrize("role,condition", [
    ("threshold_calibration_source", "normal"), ("model_selection_source", "normal"),
    ("normal_validation_source", "normal"), ("reserved_target_adaptation_normal", "normal"),
    ("final_source_test", "normal"), ("final_target_test", "normal"), ("model_train_source_normal", "anomaly"),
])
def test_optimizer_rejects_unapproved_parents_before_reading_activations(role, condition):
    root = Path(__file__).resolve().parents[2]
    policy = load_leakage_spec(root / "configs/leakage/mimii_due_pump_development_v2.toml", root)
    key = "synthetic:blocked"
    parent = RecordingIdentity(key, key, "a" * 64, "00", "source", "synthetic", "synthetic", condition,
                               key, "none", role, "synthetic")
    with pytest.raises(ValueError, match="forbidden"):
        fit_embedding_layer(None, None, [key], {key: parent}, policy,
                            SectionAdaptationSpec(7, 2, 3, 0.001, 5.0, 1.0))
