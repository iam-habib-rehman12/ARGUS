"""Unit tests for parent-safe environmental noise split isolation."""

from __future__ import annotations

import unittest

from argus.audio.mimii_demand_dataset import EVAL_NOISE_ROLE, TRAIN_NOISE_ROLE
from argus.audio.noise_lineage import (
    NoiseLineageLeakageError,
    NoiseWindowIdentity,
    ParentNoiseRecording,
    slice_parent_safe_noise_windows,
    verify_noise_split_isolation,
)


class NoiseLineageTest(unittest.TestCase):
    def setUp(self) -> None:
        self.train_parent = ParentNoiseRecording(
            noise_id="train_parent_01",
            file_sha256="a" * 64,
            archive_group_id="archive_group_train",
            sample_rate_hz=16000,
            total_samples=96000,  # Exactly 3 windows of 32,000 samples
            assigned_role=TRAIN_NOISE_ROLE,
        )
        self.eval_parent = ParentNoiseRecording(
            noise_id="eval_parent_01",
            file_sha256="b" * 64,
            archive_group_id="archive_group_eval",
            sample_rate_hz=16000,
            total_samples=64000,  # Exactly 2 windows of 32,000 samples
            assigned_role=EVAL_NOISE_ROLE,
        )

    def test_window_slicing_inherits_parent_role_and_lineage(self) -> None:
        windows = slice_parent_safe_noise_windows(self.train_parent, window_samples=32000)
        self.assertEqual(len(windows), 3)

        for idx, w in enumerate(windows):
            self.assertEqual(w.parent_file_sha256, self.train_parent.file_sha256)
            self.assertEqual(w.archive_group_id, self.train_parent.archive_group_id)
            self.assertEqual(w.inherited_role, TRAIN_NOISE_ROLE)
            self.assertEqual(w.window_index, idx)
            self.assertEqual(w.start_sample, idx * 32000)
            self.assertEqual(w.end_sample, (idx + 1) * 32000)

    def test_disjoint_noise_splits_pass_verification(self) -> None:
        train_windows = slice_parent_safe_noise_windows(self.train_parent, window_samples=32000)
        eval_windows = slice_parent_safe_noise_windows(self.eval_parent, window_samples=32000)

        # Should not raise
        verify_noise_split_isolation(train_windows, eval_windows)

    def test_adjacent_window_leakage_from_same_parent_is_blocked(self) -> None:
        # Deliberately attempt adjacent-window leakage: window 0 and 1 into train, window 2 into eval
        windows = slice_parent_safe_noise_windows(self.train_parent, window_samples=32000)
        train_slice = [windows[0], windows[1]]
        # Contaminate eval split with window 2 from the SAME parent recording
        leaked_eval_window = NoiseWindowIdentity(
            window_id=windows[2].window_id,
            parent_file_sha256=windows[2].parent_file_sha256,
            archive_group_id=windows[2].archive_group_id,
            window_index=windows[2].window_index,
            start_sample=windows[2].start_sample,
            end_sample=windows[2].end_sample,
            inherited_role=EVAL_NOISE_ROLE,
        )

        with self.assertRaisesRegex(NoiseLineageLeakageError, "Parent-safe noise leakage detected"):
            verify_noise_split_isolation(train_slice, [leaked_eval_window])

    def test_archive_group_leakage_is_blocked(self) -> None:
        # Different parent file hash, but belonging to the SAME archive group/session
        leaked_parent = ParentNoiseRecording(
            noise_id="leaked_parent_02",
            file_sha256="c" * 64,
            archive_group_id=self.train_parent.archive_group_id,  # Shared archive group!
            sample_rate_hz=16000,
            total_samples=32000,
            assigned_role=EVAL_NOISE_ROLE,
        )
        train_windows = slice_parent_safe_noise_windows(self.train_parent, window_samples=32000)
        eval_windows = slice_parent_safe_noise_windows(leaked_parent, window_samples=32000)

        with self.assertRaisesRegex(NoiseLineageLeakageError, "Archive group noise leakage detected"):
            verify_noise_split_isolation(train_windows, eval_windows)

    def test_incomplete_tail_discarded(self) -> None:
        parent_with_tail = ParentNoiseRecording(
            noise_id="parent_tail",
            file_sha256="d" * 64,
            archive_group_id="archive_d",
            sample_rate_hz=16000,
            total_samples=40000,  # 32,000 + 8,000 tail
            assigned_role=TRAIN_NOISE_ROLE,
        )
        windows = slice_parent_safe_noise_windows(parent_with_tail, window_samples=32000)
        self.assertEqual(len(windows), 1)
        self.assertEqual(windows[0].end_sample, 32000)


if __name__ == "__main__":
    unittest.main()
