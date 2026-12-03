"""Train the complete paired batch on generated inputs and verify the freeze."""

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import shutil
from types import SimpleNamespace
import tomllib

import pytest

from argus.governance import b5_paired_evaluation as evaluation, b5_paired_fit_launch as launch
from argus.governance import model_p_compactness_launch as model_p
from argus.governance.b5_input_admission import _canonical
from argus.governance.matched_reference_admitted_packages import AdmittedPackages, MachineParent, NoiseParent
from argus.governance.matched_reference_input_projection import EVAL_NOISE_ROLE, TRAIN_NOISE_ROLE
from argus.models import matched_reference_augmentation as bridge
from argus.models import matched_reference_fit_runner as runner
from argus.models import model_p_compactness_run as treatment
from argus.models.matched_reference_frozen_selection import catalog_sha256, logmel_policy_sha256, score_frozen_selection


ROOT = Path(__file__).resolve().parents[2]
BRIDGE = ROOT / "configs/experiments/b5_matched_reference_augmentation_bridge_v1.toml"
BINDING = {"input_kind": "generated", "plan_sha256": "a" * 64}


@pytest.fixture(scope="module")
def fixture_panel():
    config = bridge.load_augmentation_bridge_spec(BRIDGE, ROOT)
    generated = bridge.generate_waveform_fixtures()
    machine = []
    machine_buffers = {}
    for cohort in generated.cohorts.values():
        for position in cohort:
            item = replace(position.identity, file_id=position.identity.file_id.replace("synthetic:", "generated:"))
            machine.append(MachineParent(item, f"data/raw/generated/{len(machine)}.wav"))
            machine_buffers[item.file_id] = position.wav_bytes
    noise = []
    noise_buffers = {}
    for source in (generated.training_noise, generated.reserved_noise):
        parent = source.identity
        noise.append(NoiseParent(parent.noise_id, f"{launch.noise.NOISE_ROOT}/generated-{len(noise)}.wav",
                                 parent.file_sha256, hashlib.sha256(parent.archive_group_id.encode()).hexdigest(),
                                 parent.assigned_role, True, parent.total_samples, len(source.wav_bytes)))
        noise_buffers[parent.noise_id] = source.wav_bytes
    return (config.comparison.contract, config.features,
            AdmittedPackages("generated-b5-fit", tuple(machine), tuple(noise)), machine_buffers, noise_buffers)


@pytest.fixture(scope="module")
def frozen_batch(fixture_panel, tmp_path_factory):
    contract, features, packages, machine, noise = fixture_panel
    opened = {"machine": [], "noise": []}

    def read_machine(parent):
        assert parent.identity.split_role in (runner.TRAIN_ROLE, runner.CALIBRATION_ROLE)
        opened["machine"].append(parent.identity.file_id)
        return machine[parent.identity.file_id]

    def read_training_noise(parent):
        assert parent.pool_role == TRAIN_NOISE_ROLE
        opened["noise"].append(parent.file_id)
        return noise[parent.file_id]

    directory = tmp_path_factory.mktemp("generated-b5-freeze") / "fit"
    binding = {**BINDING, "catalog_sha256": catalog_sha256(packages),
               "logmel_policy_sha256": logmel_policy_sha256(features)}
    report = runner.run_paired_fit(
        contract, features, packages, read_machine=read_machine, read_training_noise=read_training_noise,
        destination=directory, binding=binding,
    )
    return contract, directory, report, opened, binding


def test_all_six_real_trainer_states_restore_from_one_generated_fit(frozen_batch):
    contract, directory, report, opened, binding = frozen_batch
    assert len(set(opened["machine"])) == len(opened["machine"]) == 6
    assert len(opened["noise"]) == 1
    expected = [(seed, arm) for seed in runner.PAIRED_SEEDS for arm in runner.ARMS]
    assert report["states"] == len(expected) == 6
    states = runner.verify_paired_freeze(contract, directory, freeze_sha256=report["freeze_sha256"],
                                         expected_binding=binding)
    assert [(state.seed, state.arm) for state in states] == expected
    assert all(state.threshold["calibration_record_count"] == 3 for state in states)
    assert all({ref.section for ref in state.references} == {"00", "01", "02"} for state in states)
    record = json.loads((directory / runner.FREEZE_NAME).read_bytes())
    for item in record["training_mixtures"]:
        rows = (directory / item["file"]).read_text(encoding="utf-8").splitlines()
        assert len(rows) == item["count"] > 0
        assert all(json.loads(row)["noise_crop"]["inherited_role"] == TRAIN_NOISE_ROLE for row in rows)


@pytest.mark.parametrize("failure", ["incomplete", "tampered", "wrong-binding", "unpublished"])
def test_freeze_verifier_rejects_incomplete_or_changed_states(frozen_batch, tmp_path, failure):
    contract, original, report, _, binding = frozen_batch
    directory = tmp_path / "fit"
    shutil.copytree(original, directory)
    pinned = report["freeze_sha256"]
    manifest = directory / runner.FREEZE_NAME
    if failure == "incomplete":
        record = json.loads(manifest.read_bytes())
        record["states"].pop()
        raw = _canonical(record).encode()
        manifest.write_bytes(raw)
        pinned = hashlib.sha256(raw).hexdigest()
    elif failure == "tampered":
        (directory / f"{runner.PAIRED_SEEDS[0]}-control.npz").write_bytes(b"tampered")
    elif failure == "wrong-binding":
        binding = {"input_kind": "generated", "plan_sha256": "b" * 64}
    else:
        manifest.unlink()
    with pytest.raises((ValueError, FileNotFoundError)):
        runner.verify_paired_freeze(contract, directory, freeze_sha256=pinned, expected_binding=binding)


def test_frozen_selection_scores_complete_grid_within_seed_pairs(frozen_batch, fixture_panel):
    contract, directory, report, _, binding = frozen_batch
    _, features, packages, machine, noise = fixture_panel
    opened_machine, opened_noise = [], []

    def read_machine(parent):
        assert parent.identity.split_role == runner.SELECTION_ROLE
        opened_machine.append(parent.identity.file_id)
        return machine[parent.identity.file_id]

    def read_noise(parent):
        assert parent.pool_role == EVAL_NOISE_ROLE
        opened_noise.append(parent.file_id)
        return noise[parent.file_id]

    result = score_frozen_selection(contract, features, packages, freeze_directory=directory,
        freeze_sha256=report["freeze_sha256"], expected_binding=binding,
        read_selection=read_machine, read_reserved_noise=read_noise)
    summary = result["summary"]
    assert result["freeze_sha256"] == report["freeze_sha256"]
    assert len(set(opened_machine)) == len(opened_machine) == 6
    assert len(opened_noise) == 1
    assert len(summary["metric_cells"]) == 90
    assert len(summary["paired_difference_cells"]) == 45
    assert summary["uncertainty"]["status"] == "DESCRIPTIVE_ONLY"
    rows = result["recording_scores"]
    assert len(rows) == 180
    paired = {}
    for row in rows:
        condition = row["evaluation_condition"]
        key = (row["model_seed"], condition, row["parent_file_id"])
        crop = row.get("noise_crop")
        state = (row["view_features_sha256"], row["view_lineage_sha256"], crop)
        if condition != "clean":
            assert crop["inherited_role"] == EVAL_NOISE_ROLE
            assert crop["end_sample"] - crop["start_sample"] == 160000
        else:
            assert crop is None
        assert paired.setdefault(key, state) == state
    file_id = opened_machine[0]
    views = [paired[seed, "demand_snr_+12db", file_id] for seed in runner.PAIRED_SEEDS]
    assert len({view[2]["start_sample"] for view in views}) == 3
    assert len({paired[seed, "clean", file_id][0] for seed in runner.PAIRED_SEEDS}) == 1


@pytest.mark.parametrize("failure", ["wrong_freeze_digest", "different_catalog", "different_logmel"])
def test_frozen_selection_rejects_before_audio(frozen_batch, fixture_panel, failure):
    contract, directory, report, _, binding = frozen_batch
    _, features, packages, _, _ = fixture_panel
    freeze_sha256 = report["freeze_sha256"]
    if failure == "wrong_freeze_digest":
        freeze_sha256 = "f" * 64
    elif failure == "different_catalog":
        packages = replace(packages, grant_id="another-grant")
    else:
        features = replace(features, minimum_power=1e-7)

    def forbidden(_):
        pytest.fail("Rejected selection reached an audio reader")

    with pytest.raises(ValueError, match="digest differs|catalog differs|log-mel policy differs"):
        score_frozen_selection(contract, features, packages, freeze_directory=directory,
            freeze_sha256=freeze_sha256, expected_binding=binding,
            read_selection=forbidden, read_reserved_noise=forbidden)


@pytest.mark.parametrize("tampered", [False, True])
def test_evaluation_launcher_consumes_freeze_and_scopes_audio_reads(tmp_path, fixture_panel, frozen_batch,
                                                            monkeypatch, tampered):
    contract, freeze, fit_report, _, binding = frozen_batch
    _, features, packages, machine, noise = fixture_panel
    root = tmp_path.resolve()
    (root / "outputs").mkdir()
    shutil.copytree(freeze, root / "outputs/generated-freeze")
    if tampered:
        (root / "outputs/generated-freeze/freeze.json").write_bytes(b"tampered")
    artifacts = []
    for key in ("outcome_bytes", "audit_bytes", "machine_bytes", "noise_bytes"):
        relative = f"outputs/{key}.json"
        data = key.encode()
        (root / relative).write_bytes(data)
        artifacts.append({"buffer_key": key, "relative_path": relative,
                          "sha256": hashlib.sha256(data).hexdigest(), "maximum_bytes": 128})
    machine_expected = [parent for parent in packages.machine_parents if parent.identity.split_role == runner.SELECTION_ROLE]
    noise_expected = [parent for parent in packages.noise_parents if parent.pool_role == EVAL_NOISE_ROLE]
    audio = {parent.repository_relative_path: machine[parent.identity.file_id] for parent in machine_expected}
    audio.update({parent.repository_relative_path: noise[parent.file_id] for parent in noise_expected})
    for relative, raw in audio.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    admission = SimpleNamespace(machine_paths=SimpleNamespace(raw_root_relative_path="data/raw/generated"),
        archive_roles=SimpleNamespace(evaluation_archive_sha256s=[parent.archive_sha256 for parent in noise_expected]))
    monkeypatch.setattr(evaluation, "load_admitted_packages", lambda _admission, **buffers: packages)
    review = {"scope_sha256": "a" * 64, "producing_commit": "b" * 40, "scope": {
        "admitted_artifacts": artifacts, "reserved_archive_groups": 1, "metric_cells": 90,
        "freeze": {"directory": "outputs/generated-freeze"}, "audio_open_budget": {
            runner.SELECTION_ROLE: 6, EVAL_NOISE_ROLE: 1, TRAIN_NOISE_ROLE: 0,
            runner.TRAIN_ROLE: 0, runner.CALIBRATION_ROLE: 0,
        },
    }}
    archived_fit = {**fit_report, "binding": binding}
    destination = root / evaluation.DESTINATION
    reads = []
    original = evaluation._read_once

    def record_read(path, limit, account):
        assert (destination / "attempt.json").is_file()
        reads.append(path.relative_to(root).as_posix())
        return original(path, limit, account)

    monkeypatch.setattr(evaluation, "_read_once", record_read)
    if tampered:
        with pytest.raises(evaluation.EvaluationFailed) as failure:
            evaluation._score_once(root, review, archived_fit, admission, contract, features)
        assert failure.value.receipt["failure_stage"] == "verify_freeze_and_score"
        assert len(reads) == 4
        assert not (destination / "report.json").exists()
    else:
        receipt = evaluation._score_once(root, review, archived_fit, admission, contract, features)
        assert receipt["metric_cells"] == 90
        assert receipt["recording_scores"] == 180
        assert receipt["opened"][EVAL_NOISE_ROLE] == 1
        assert receipt["opened"][TRAIN_NOISE_ROLE] == 0
        assert set(reads[4:]) == audio.keys()
        raw = (destination / "report.json").read_bytes()
        assert hashlib.sha256(raw).hexdigest() == receipt["report_sha256"]
        assert json.loads(raw)["summary"]["uncertainty"]["status"] == "DESCRIPTIVE_ONLY"
        assert json.loads((destination / "receipt.json").read_bytes()) == receipt
    with pytest.raises(FileExistsError):
        evaluation._score_once(root, review, archived_fit, admission, contract, features)
    assert len(reads) == len(set(reads))


def test_unapproved_evaluation_stops_before_reading_fit_or_artifacts(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    monkeypatch.setattr(evaluation, "PROJECT_ROOT", root)

    def forbidden(*args, **kwargs):
        pytest.fail("Evaluation proceeded without a committed approval")

    monkeypatch.setattr(evaluation, "inspect_launch", forbidden)
    monkeypatch.setattr(evaluation, "_read_once", forbidden)
    with pytest.raises(PermissionError, match="committed approval"):
        evaluation.execute_approved(root)


def test_fit_launcher_opens_only_fixed_roles_and_debits_before_reads(tmp_path, fixture_panel, monkeypatch):
    contract, features, packages, machine, noise = fixture_panel
    root = tmp_path.resolve()
    (root / "outputs").mkdir()
    artifacts = []
    for key in ("outcome_bytes", "audit_bytes", "machine_bytes", "noise_bytes"):
        relative = f"outputs/{key}.json"
        raw = key.encode()
        (root / relative).write_bytes(raw)
        artifacts.append({"buffer_key": key, "relative_path": relative,
                          "sha256": hashlib.sha256(raw).hexdigest(), "maximum_bytes": 128})
    scope = {"admitted_artifacts": artifacts,
             "machine_catalog_counts": {runner.TRAIN_ROLE: 3, runner.CALIBRATION_ROLE: 3, runner.SELECTION_ROLE: 6},
             "audio_open_budget": {runner.TRAIN_ROLE: 3, runner.CALIBRATION_ROLE: 3, runner.SELECTION_ROLE: 0,
                                   TRAIN_NOISE_ROLE: 1, EVAL_NOISE_ROLE: 0}}
    review = {"scope": scope, "scope_sha256": "e" * 64, "producing_commit": "a" * 40}
    for parent in packages.machine_parents:
        if parent.identity.split_role != runner.SELECTION_ROLE:
            path = root / parent.repository_relative_path
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(machine[parent.identity.file_id])
    for parent in packages.noise_parents:
        if parent.pool_role == TRAIN_NOISE_ROLE:
            path = root / parent.repository_relative_path
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(noise[parent.file_id])
    monkeypatch.setattr(launch, "load_admitted_packages", lambda _admission, **buffers: packages)
    admission = SimpleNamespace(machine_paths=SimpleNamespace(raw_root_relative_path="data/raw/generated"))
    reads = []
    original_read = launch._read_once

    def observe(path, limit, account):
        assert (root / launch.DESTINATION / "attempt.json").is_file()
        reads.append(path)
        return original_read(path, limit, account)

    monkeypatch.setattr(launch, "_read_once", observe)
    # The other tests exercise the real trainer and freeze on the same generated panel.
    def exercise_readers(_contract, _features, supplied, *, read_machine, read_training_noise, destination, binding):
        assert supplied is packages
        assert binding["catalog_sha256"] == catalog_sha256(packages)
        for parent in supplied.machine_parents:
            if parent.identity.split_role == runner.SELECTION_ROLE:
                with pytest.raises(KeyError):
                    read_machine(parent)
            else:
                assert read_machine(parent) == machine[parent.identity.file_id]
        for parent in supplied.noise_parents:
            if parent.pool_role == EVAL_NOISE_ROLE:
                with pytest.raises(KeyError):
                    read_training_noise(parent)
            else:
                assert read_training_noise(parent) == noise[parent.file_id]
        return {"freeze_sha256": "b" * 64, "states": 6, "status": "FROZEN"}

    monkeypatch.setattr(launch, "run_paired_fit", exercise_readers)
    monkeypatch.setattr(launch, "verify_paired_freeze", lambda *args, **kwargs: None)
    receipt = launch._fit_once(root, review, admission, contract, features)
    assert receipt["opened"] == {"admitted_artifacts": 4, runner.TRAIN_ROLE: 3,
                                 runner.CALIBRATION_ROLE: 3, TRAIN_NOISE_ROLE: 1}
    with pytest.raises(FileExistsError):
        launch._fit_once(root, review, admission, contract, features)
    assert len(set(reads)) == len(reads) == 11


def test_fit_launch_rejects_missing_approval_before_preflight_or_artifacts(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    monkeypatch.setattr(launch, "PROJECT_ROOT", root)

    def forbidden(*args, **kwargs):
        pytest.fail("Unapproved fit advanced past the authorization check")

    monkeypatch.setattr(launch, "inspect_launch", forbidden)
    monkeypatch.setattr(launch, "_read_once", forbidden)
    with pytest.raises(PermissionError, match="committed approval"):
        launch.execute_approved(root)
    assert not (root / launch.DESTINATION).exists()


def test_model_p_launch_reuses_generated_controls_and_freezes_before_selection(frozen_batch, fixture_panel,
                                                                           tmp_path, monkeypatch):
    contract, control_dir, old_fit, _, binding = frozen_batch
    _, features, packages, machine, noise = fixture_panel
    frozen = json.loads((control_dir / runner.FREEZE_NAME).read_bytes())
    controls = {state["seed"]: treatment.read_control_state(contract, control_dir, state, state["seed"])
                for state in frozen["states"] if state["arm"] == "control"}
    archived = score_frozen_selection(contract, features, packages, freeze_directory=control_dir,
        freeze_sha256=old_fit["freeze_sha256"], expected_binding=binding,
        read_selection=lambda parent: machine[parent.identity.file_id], read_reserved_noise=lambda parent: noise[parent.file_id])
    root = tmp_path.resolve()
    (root / "outputs").mkdir()
    artifacts = []
    for key in ("outcome_bytes", "audit_bytes", "machine_bytes", "noise_bytes"):
        path = root / "outputs" / (key + ".json")
        raw = key.encode()
        path.write_bytes(raw)
        artifacts.append({"buffer_key": key, "relative_path": path.relative_to(root).as_posix(),
                          "sha256": hashlib.sha256(raw).hexdigest(), "maximum_bytes": 128})
    for parent in packages.machine_parents:
        path = root / parent.repository_relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(machine[parent.identity.file_id])
    budget = {runner.TRAIN_ROLE: 3, runner.CALIBRATION_ROLE: 3, runner.SELECTION_ROLE: 6,
              TRAIN_NOISE_ROLE: 0, EVAL_NOISE_ROLE: 0}
    plan = tomllib.loads((ROOT / model_p.PROPOSAL).read_text(encoding="utf-8"))
    review = {"scope_sha256": "a" * 64, "producing_commit": "b" * 40, "scope": {
        "destination": model_p.DESTINATION, "admitted_artifacts": artifacts, "audio_open_budget": budget,
        "comparison": plan["comparison"], "advancement_rule_to_approve": plan["proposed_selection_rule"],
        "freeze": {"sha256": old_fit["freeze_sha256"]}, "metric_cells": 18, "recording_scores": 36,
    }}
    monkeypatch.setattr(model_p, "load_admitted_packages", lambda _admission, **buffers: packages)
    admission = SimpleNamespace(machine_paths=SimpleNamespace(raw_root_relative_path="data/raw/generated"))
    destination = root / model_p.DESTINATION
    reads = []
    original = model_p._read_once

    def observe(path, limit, account):
        assert (destination / "attempt.json").is_file()
        if path.name in {f"{index}.wav" for index, parent in enumerate(packages.machine_parents, 1)
                         if parent.identity.split_role == runner.SELECTION_ROLE}:
            assert (destination / "freeze.json").is_file()
            assert len(list(destination.glob("*-treatment.npz"))) == 3
        reads.append(path)
        return original(path, limit, account)

    monkeypatch.setattr(model_p, "_read_once", observe)
    receipt = model_p._run_once(root, review, admission, contract, features, (frozen, controls, archived))
    assert receipt["opened"] == {"admitted_artifacts": 4, **budget}
    assert receipt["metric_cells"] == 18 and receipt["recording_scores"] == 36
    assert len(reads) == len(set(reads)) == 16
    raw = (destination / "report.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == receipt["report_sha256"]
    result = json.loads(raw)
    assert result["summary"]["uncertainty"]["status"] == "DESCRIPTIVE_ONLY"
    assert len(result["advancement_screen"]["checks"]) == 5
    with pytest.raises(FileExistsError):
        model_p._run_once(root, review, admission, contract, features, (frozen, controls, archived))

    def forbid_optimizer(*args, **kwargs):
        pytest.fail("A feature mismatch reached the treatment trainer")

    def before_fit(parent):
        assert parent.identity.split_role in runner.FIT_OPERATIONS
        return machine[parent.identity.file_id]

    monkeypatch.setattr(treatment, "train_streaming_compact_cnn", forbid_optimizer)
    mismatch = {**frozen, "training_features_sha256": "f" * 64}
    with pytest.raises(ValueError, match="calibration differs from frozen control"):
        treatment.run_compactness_ablation(contract, features, packages, control_freeze=mismatch, controls=controls,
            control_report=archived, read_machine=before_fit, destination=destination, weight=0.05, rule=None, binding={})


def test_model_p_denies_unapproved_execution_before_preflight_or_inputs(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    monkeypatch.setattr(model_p, "PROJECT_ROOT", root)

    def forbidden(*args, **kwargs):
        pytest.fail("Unapproved Model P advanced past the authorization check")

    monkeypatch.setattr(model_p, "inspect_launch", forbidden)
    monkeypatch.setattr(model_p, "_read_once", forbidden)
    with pytest.raises(PermissionError, match="scope, recipe and advancement rule"):
        model_p.execute_approved(root)


def test_protected_machine_or_overlapping_noise_rejects_before_any_read(fixture_panel):
    contract, features, packages, _, _ = fixture_panel
    parent = packages.machine_parents[0]
    protected = replace(parent, identity=replace(parent.identity, split_role="final_target_test"))
    train = next(item for item in packages.noise_parents if item.pool_role == TRAIN_NOISE_ROLE)
    reserved = next(item for item in packages.noise_parents if item.pool_role == EVAL_NOISE_ROLE)
    duplicate = replace(reserved, file_sha256=train.file_sha256)

    def forbidden(*args):
        pytest.fail("Cohort rejection reached a waveform reader")

    for corrupted in (
        replace(packages, machine_parents=(protected, *packages.machine_parents[1:])),
        replace(packages, noise_parents=(train, duplicate)),
    ):
        with pytest.raises(ValueError):
            runner.prepare_fit_inputs(contract, features, corrupted,
                                      read_machine=forbidden, read_training_noise=forbidden)


def test_failed_fit_leaves_no_published_freeze(fixture_panel, tmp_path, monkeypatch):
    contract, features, packages, machine, noise = fixture_panel

    def fail(*args):
        raise ValueError("Generated fit failure")

    monkeypatch.setattr(runner, "_fit_seed", fail)
    directory = tmp_path / "failed-fit"
    args = dict(read_machine=lambda parent: machine[parent.identity.file_id],
                read_training_noise=lambda parent: noise[parent.file_id],
                destination=directory, binding=BINDING)
    with pytest.raises(ValueError, match="Generated fit failure"):
        runner.run_paired_fit(contract, features, packages, **args)
    assert (directory / "debit.json").is_file()
    assert not (directory / runner.FREEZE_NAME).exists()
    with pytest.raises(FileExistsError):
        runner.run_paired_fit(contract, features, packages, **args)
