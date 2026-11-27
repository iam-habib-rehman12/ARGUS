"""Train the complete paired batch on generated inputs and verify the freeze."""

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import shutil

import pytest

from argus.governance.b5_input_admission import _canonical
from argus.governance.matched_reference_admitted_packages import AdmittedPackages, MachineParent, NoiseParent
from argus.governance.matched_reference_input_projection import EVAL_NOISE_ROLE, TRAIN_NOISE_ROLE
from argus.models import matched_reference_augmentation as bridge
from argus.models import matched_reference_fit_runner as runner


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
        noise.append(NoiseParent(parent.noise_id, f"data/raw/generated/noise-{len(noise)}.wav",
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
    report = runner.run_paired_fit(
        contract, features, packages, read_machine=read_machine, read_training_noise=read_training_noise,
        destination=directory, binding=BINDING,
    )
    return contract, directory, report, opened


def test_all_six_real_trainer_states_restore_from_one_generated_fit(frozen_batch):
    contract, directory, report, opened = frozen_batch
    assert len(set(opened["machine"])) == len(opened["machine"]) == 6
    assert len(opened["noise"]) == 1
    expected = [(seed, arm) for seed in runner.PAIRED_SEEDS for arm in runner.ARMS]
    assert report["states"] == len(expected) == 6
    states = runner.verify_paired_freeze(contract, directory, freeze_sha256=report["freeze_sha256"],
                                         expected_binding=BINDING)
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
    contract, original, report, _ = frozen_batch
    directory = tmp_path / "fit"
    shutil.copytree(original, directory)
    pinned = report["freeze_sha256"]
    binding = BINDING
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
