"""Verify noise staging and legacy crop coordinates with generated buffers."""

from dataclasses import replace
import hashlib
from io import BytesIO
import json
from pathlib import Path
import wave

import pytest

from argus.governance import b5_training_noise_verification as verification
from argus.governance.matched_reference_admitted_packages import NoiseParent
from tests.governance.test_matched_reference_admitted_packages import (
    generated_batch, paths, producer, repin_generated_batch,
)


ROOT = Path(__file__).resolve().parents[2]


def wav_bytes(frames=160_032, rate=16_000):
    buffer = BytesIO()
    with wave.open(buffer, "wb") as writer:
        writer.setparams((1, 2, rate, frames, "NONE", "not compressed"))
        writer.writeframes(b"\x02\x00" * frames)
    return buffer.getvalue()


@pytest.fixture
def noise_batch(tmp_path, generated_batch):
    root = tmp_path.resolve()
    binding, buffers = generated_batch
    train_paths = []

    def prepare_noise(package):
        for index, row in enumerate(package["records"]):
            relative = f"{verification.NOISE_ROOT}/generated/{index}.wav"
            row["relative_path"] = relative
            if row["pool_role"] == verification.TRAIN_NOISE_ROLE:
                payload = wav_bytes(frames=160_032 + index)
                path = root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(payload)
                train_paths.append(path)
                row.update(observed_size_bytes=str(len(payload)), sample_count=str(160_032 + index),
                           observed_file_sha256=hashlib.sha256(payload).hexdigest())

    binding = repin_generated_batch(binding, buffers, "noise", prepare_noise)
    artifacts = verification._artifacts(binding, json.loads(buffers["outcome_bytes"]))
    for item in artifacts:
        path = root / item.relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(buffers[item.buffer_key])
    return root, binding, artifacts, root / verification.DESTINATION, train_paths


def test_batch_opens_only_pinned_artifacts_and_training_wavs_once(noise_batch, monkeypatch):
    root, binding, artifacts, output, training = noise_batch
    calls = []
    original = Path.open

    def observe(path, mode="r", *args, **kwargs):
        if mode == "rb":
            assert (output / "debit.json").is_file()
            calls.append(path)
        return original(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", observe)
    result = verification._verify_batch(root, binding, artifacts, output, "scope", "commit")
    assert calls == [root / item.relative_path for item in artifacts] + sorted(training)
    assert result["opened"] == {"artifacts": 4, "training_noise": len(training),
                                "reserved_noise": 0, "machine_audio": 0}
    assert result["status"] == "COMPLETED"
    with original(output / "result.json", "rb") as stream:
        receipt = stream.read()
    assert hashlib.sha256(receipt).hexdigest() == result["result_sha256"]
    assert all(row["assigned_role"] == verification.TRAIN_NOISE_ROLE
               and row["start_sample"] == 0 and row["end_sample"] == row["total_samples"]
               for row in json.loads(receipt)["parent_lineage"])
    with pytest.raises(FileExistsError):
        verification._verify_batch(root, binding, artifacts, output, "scope", "commit")
    assert len(calls) == 4 + len(training)


def test_failed_artifact_stops_before_any_wav(noise_batch):
    root, binding, artifacts, output, _ = noise_batch
    (root / artifacts[-1].relative_path).write_bytes(b"tampered")
    with pytest.raises(verification.TrainingNoiseVerificationFailed) as caught:
        verification._verify_batch(root, binding, artifacts, output, "scope", "commit")
    assert caught.value.report["failure_stage"] == "admitted_artifacts"
    assert caught.value.report["opened"] == {"artifacts": 4, "training_noise": 0,
                                             "reserved_noise": 0, "machine_audio": 0}
    assert not (output / "result.json").exists()


def test_noise_buffer_rejects_hash_mismatch_format_mismatch_and_reserved_role():
    payload = wav_bytes()
    parent = NoiseParent("noise", "data/raw/generated.wav", hashlib.sha256(payload).hexdigest(),
                         "1" * 64, verification.TRAIN_NOISE_ROLE, True, 160_032, len(payload))
    assert verification.verify_training_noise_buffer(parent, payload).total_samples == 160_032
    with pytest.raises(ValueError, match="SHA-256"):
        verification.verify_training_noise_buffer(parent, payload + b"x")
    wrong_rate = wav_bytes(rate=8_000)
    wrong_pin = replace(parent, file_sha256=hashlib.sha256(wrong_rate).hexdigest())
    with pytest.raises(ValueError, match="PCM format"):
        verification.verify_training_noise_buffer(wrong_pin, wrong_rate)
    with pytest.raises(ValueError, match="eligible training noise only"):
        verification.verify_training_noise_buffer(replace(parent, pool_role=verification.EVAL_NOISE_ROLE), payload)


def test_legacy_keyed_crop_mapping_and_within_seed_pairing():
    reserved = tuple(NoiseParent(
        f"parent-{i}", f"data/raw/{i}.wav", str(i) * 64, "a" * 64,
        verification.EVAL_NOISE_ROLE, True, 170_000, 340_044,
    ) for i in (3, 1, 2))
    seed, slot, machine = 22082026, 2, "generated-machine"
    ordered = sorted(reserved, key=lambda parent: parent.repository_relative_path)
    rng = verification._keyed_rng(seed, 100 + slot, machine, 0)
    expected = ordered[int(rng.integers(0, len(ordered)))]
    start = int(rng.integers(0, 10_001))
    crop = verification.plan_evaluation_crop(reserved, seed=seed, condition_index=slot, machine_file_id=machine)
    assert (crop.parent_file_id, crop.start_sample, crop.end_sample) == (expected.file_id, start, start + 160_000)
    assert crop == verification.plan_evaluation_crop(tuple(reversed(reserved)), seed=seed,
                                                    condition_index=slot, machine_file_id=machine)
    with pytest.raises(ValueError, match="exactly one assigned pool"):
        verification.plan_training_mix(reserved, seed=seed, epoch=0, machine_file_id=machine)
    training = tuple(replace(parent, pool_role=verification.TRAIN_NOISE_ROLE) for parent in reserved)
    for epoch in (0, 1, 2, 3):
        rng = verification._keyed_rng(seed, epoch, machine, 0)
        mix = verification.plan_training_mix(training, seed=seed, epoch=epoch, machine_file_id=machine)
        if rng.random() >= 0.5:
            assert mix is None
        else:
            picked = ordered[int(rng.integers(0, len(ordered)))]
            crop, snr = mix
            assert crop.parent_file_id == picked.file_id
            assert crop.start_sample == int(rng.integers(0, 10_001))
            assert snr == (-6, 0, 6, 12)[int(rng.integers(0, 4))]


def test_unset_approval_refuses_before_runtime(monkeypatch):
    monkeypatch.setattr(verification.seal, "APPROVAL_SHA256", None)

    def reject(*args, **kwargs):
        pytest.fail("Pending execution inspected runtime paths")

    monkeypatch.setattr(verification, "_unredirected", reject)
    with pytest.raises(PermissionError, match="requires approval"):
        verification.execute_approved(ROOT)


def test_scope_review_keeps_reserved_audio_and_experiment_blocked(monkeypatch):
    original = Path.stat
    forbidden = tuple(ROOT / prefix for prefix in ("data", "outputs", "results"))

    def guarded_stat(path, *args, **kwargs):
        assert not any(path.is_relative_to(base) for base in forbidden)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", guarded_stat)
    scope = verification.inspect_scope(ROOT)["scope"]
    assert scope["noise_audio_open_budgets"]["reserved"] == scope["machine_audio_open_budget"] == 0
    assert scope["experiment_query_budget"] == 0
    assert scope["paired_comparison_plan"]["trained_batch_frozen"] is False
    assert len(scope["artifact_read_order"]) == 4
