"""Source-panel admission fails before the caller can open a waveform."""

from dataclasses import replace
import hashlib
from pathlib import Path

import pytest
import torch

from argus.data.leakage import RecordingIdentity, load_leakage_spec, membership_sha256
from argus.governance.matched_reference_admitted_packages import AdmittedPackages, MachineParent
from argus.models.panns_source_comparison import CALIBRATION, SELECTION, TRAIN, SourcePanel, run_source_comparison


@pytest.mark.parametrize("change, message", [
    ("protected_role", "outside the source-only comparison"),
    ("ancestor_role_crossing", "crosses roles"),
    ("calibration_substitution", "differs from the pinned"),
    ("selection_byte_substitution", "differs from the pinned"),
    ("duplicate_file", "Duplicate or invalid parent"),
])
def test_source_runner_checks_full_panel_before_any_waveform_read(change, message):
    root = Path(__file__).resolve().parents[2]
    policy = load_leakage_spec(root / "configs/leakage/mimii_due_pump_development_v2.toml", root)
    parents = []
    for section in ("00", "01", "02"):
        for role, condition in ((TRAIN, "normal"), (CALIBRATION, "normal"),
                                (SELECTION, "normal"), (SELECTION, "anomaly")):
            file_id = f"synthetic:{section}:{role}:{condition}"
            identity = RecordingIdentity(file_id, f"{file_id}.wav", hashlib.sha256(file_id.encode()).hexdigest(),
                                         section, "source", "synthetic", "synthetic", condition, file_id,
                                         "none", role, "synthetic")
            parents.append(MachineParent(identity, f"generated/{len(parents)}.wav"))
    rows = [parent.identity for parent in parents]
    panel = SourcePanel(3, 1, 1, membership_sha256(row.file_id for row in rows if row.split_role == CALIBRATION),
                        {row.file_id: (row.section, int(row.condition_label == "anomaly"), row.file_sha256)
                         for row in rows if row.split_role == SELECTION})
    if change == "protected_role":
        parents[0] = replace(parents[0], identity=replace(rows[0], split_role="final_target_test"))
    elif change == "ancestor_role_crossing":
        parents[1] = replace(parents[1], identity=replace(rows[1], parent_recording_lineage=rows[0].parent_recording_lineage))
    elif change == "calibration_substitution":
        parents[1] = replace(parents[1], identity=replace(rows[1], file_id="synthetic:replacement"))
    elif change == "selection_byte_substitution":
        parents[2] = replace(parents[2], identity=replace(rows[2], file_sha256="e" * 64))
    else:
        parents.append(parents[0])

    def read_machine(_parent):
        pytest.fail("Invalid cohort reached the waveform reader")

    encoders = {arm: torch.nn.Identity().eval() for arm in ("random", "pretrained")}
    with pytest.raises(ValueError, match=message):
        run_source_comparison(policy, AdmittedPackages("generated", tuple(parents), ()), panel,
                              read_machine=read_machine, encoders=encoders, width=1024, projection_dimension=64,
                              fpr_cap=0.1)
