"""Generated identity witnesses; never load dataset manifests or recording bytes."""

from dataclasses import replace
from pathlib import Path
from types import MappingProxyType
from unittest.mock import patch

import pytest

from argus.audio.waveform import decode_verified_waveform
from argus.data.leakage import (
    DEVELOPMENT_OPERATIONS, DEVELOPMENT_POLICY_ID, EXPECTED_OPERATIONS,
    PROTECTED_DEVELOPMENT_ROLES, RecordingIdentity, STRICT_DG, TARGET_ASSISTED,
    OperationPolicy, authorize_operation, load_leakage_spec, validate_derivative_records,
)

ROOT = Path(__file__).resolve().parents[2]
V1 = ROOT / "configs/leakage/mimii_due_pump_primary_v1.toml"
V2 = ROOT / "configs/leakage/mimii_due_pump_development_v2.toml"


def identity(role="model_train_source_normal", condition="normal", **changes):
    return replace(RecordingIdentity(
        "synthetic:access", "synthetic.fixture", "a" * 64, "00", "source",
        "synthetic", "synthetic", condition, "synthetic:session", "none", role, "fit",
    ), **changes)


def authorize(row, operation, config=V2, protocol=STRICT_DG):
    return authorize_operation(load_leakage_spec(config, ROOT), {row.file_id: row},
                               operation=operation, protocol_family=protocol,
                               input_file_ids=[row.file_id])


@pytest.mark.parametrize("config", [V1, V2])
@pytest.mark.parametrize("role", sorted(PROTECTED_DEVELOPMENT_ROLES))
@pytest.mark.parametrize("operation", sorted(set(EXPECTED_OPERATIONS) | set(DEVELOPMENT_OPERATIONS)))
def test_every_protected_role_is_rejected_for_every_operation(config, role, operation):
    with pytest.raises(ValueError):
        authorize(identity(role), operation, config)


@pytest.mark.parametrize("operation", ["model_fitting", "normalization_fitting",
                                      "feature_transform_fitting", "reference_fitting"])
@pytest.mark.parametrize("role", ["model_selection_source", "threshold_calibration_source"])
def test_nontraining_cohorts_cannot_fit_models_or_transforms(operation, role):
    with pytest.raises(ValueError, match="forbidden"):
        authorize(identity(role), operation)


@pytest.mark.parametrize("operation", sorted(DEVELOPMENT_OPERATIONS))
def test_anomalous_training_identity_is_never_admitted(operation):
    with pytest.raises(ValueError, match="forbidden"):
        authorize(identity(condition="anomaly"), operation)


@pytest.mark.parametrize("role", sorted(PROTECTED_DEVELOPMENT_ROLES))
def test_waveform_decoder_rejects_before_audit_or_filesystem_access(role):
    class UnreadableAudit:
        def get(self, *args):
            raise AssertionError("Protected audit was consulted")

    with patch("argus.audio.waveform._safe_raw_path", side_effect=AssertionError("Path accessed")), \
            pytest.raises(ValueError, match="forbidden"):
        decode_verified_waveform(None, identity(role), UnreadableAudit())


def test_source_domain_and_index_identity_are_required():
    with pytest.raises(ValueError, match="domain"):
        authorize(identity(domain="target"), "development_cache_write")
    row = identity()
    with pytest.raises(ValueError, match="identity differ"):
        authorize_operation(load_leakage_spec(V2, ROOT), {"other": row},
                            operation="model_fitting", protocol_family=STRICT_DG,
                            input_file_ids=["other"])


def test_calibration_is_normal_only_and_selection_retains_both_labels():
    result = authorize(identity("threshold_calibration_source"), "normal_only_threshold_fitting")
    assert result["development_policy_id"] == DEVELOPMENT_POLICY_ID
    for operation in ("normal_only_threshold_fitting", "threshold_diagnostics"):
        with pytest.raises(ValueError, match="Condition anomaly"):
            authorize(identity("threshold_calibration_source", "anomaly"), operation)
    for condition in ("normal", "anomaly"):
        authorize(identity("model_selection_source", condition), "model_comparison")
        authorize(identity("model_selection_source", condition), "training_diagnostics")


def test_legacy_configuration_cannot_restore_target_assisted_or_supervised_permissions():
    with pytest.raises(ValueError):
        authorize(identity("reserved_target_adaptation_normal"), "target_assisted_model_fitting", V1, TARGET_ASSISTED)
    with pytest.raises(ValueError):
        authorize(identity("threshold_calibration_source"), "supervised_threshold_fitting", V1)
    with pytest.raises(ValueError):
        authorize(identity(), "normal_only_early_stopping", V1)


def test_policy_cannot_be_weakened_in_configuration_or_in_memory(tmp_path):
    source = V2.read_text(encoding="utf-8")
    path = tmp_path / "unsafe.toml"
    path.write_text(source.replace('[operations.reference_fitting]\nallowed_roles = ["model_train_source_normal"]',
                                   '[operations.reference_fitting]\nallowed_roles = ["model_selection_source"]'), encoding="utf-8")
    with pytest.raises(ValueError, match="Unsafe permission"):
        load_leakage_spec(path, ROOT)
    spec = load_leakage_spec(V2, ROOT)
    policies = dict(spec.operation_policies)
    policies["model_fitting"] = OperationPolicy(frozenset({"model_selection_source"}), frozenset(), frozenset({STRICT_DG}), False)
    row = identity("model_selection_source")
    with pytest.raises(ValueError, match="in-memory"):
        authorize_operation(replace(spec, operation_policies=MappingProxyType(policies)), {row.file_id: row},
                            operation="model_fitting", protocol_family=STRICT_DG, input_file_ids=[row.file_id])


def test_derivative_lineage_and_bounds_remain_mandatory():
    row = identity()
    derivative = {"artifact_id": "synthetic:window", "artifact_kind": "window", "parent_file_id": row.file_id,
                  "parent_file_sha256": row.file_sha256, "inherited_split_role": row.split_role,
                  "inherited_access_class": row.access_class, "parent_recording_lineage": row.parent_recording_lineage,
                  "start_sample": 0, "end_sample": 32000}
    spec = load_leakage_spec(V2, ROOT)
    for change in ({"parent_file_sha256": "b" * 64}, {"inherited_split_role": "model_selection_source"},
                   {"parent_recording_lineage": "different"}, {"start_sample": -1}, {"end_sample": True}):
        with pytest.raises(ValueError):
            validate_derivative_records(spec, {row.file_id: row}, [{**derivative, **change}],
                                        operation="development_cache_write", protocol_family=STRICT_DG)
    validate_derivative_records(spec, {row.file_id: row}, [derivative],
                                operation="development_cache_write", protocol_family=STRICT_DG)
