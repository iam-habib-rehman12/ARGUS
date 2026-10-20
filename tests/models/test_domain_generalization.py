"""Unit tests for Proposed Model P domain-generalisation mechanisms (PSD §20, ER-07)."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from argus.models.domain_generalization import (
    FORBIDDEN_DG_ROLES,
    DomainGeneralizationLeakageError,
    DomainGeneralizationSpec,
    SectionBalancedBatchSampler,
    SectionCenterCompactnessLoss,
)


class DomainGeneralizationTest(unittest.TestCase):
    def test_section_balanced_batch_sampler_yields_exact_equal_section_counts(self) -> None:
        # 60 samples per section (00 -> 0, 01 -> 1, 02 -> 2), total 180
        labels = np.repeat(np.asarray([0, 1, 2], dtype=np.int64), 60)
        roles = ["model_train_source_normal"] * 180
        anom = np.zeros(180, dtype=np.int64)

        sampler = SectionBalancedBatchSampler(
            labels,
            samples_per_section=15,
            seed=22082026,
            split_roles=roles,
            anomaly_labels=anom,
        )
        self.assertEqual(len(sampler), 4)
        self.assertEqual(sampler.batch_size, 45)

        seen_indices: list[int] = []
        for batch in sampler:
            self.assertEqual(len(batch), 45)
            batch_classes = labels[np.asarray(batch)]
            for cls_idx in (0, 1, 2):
                self.assertEqual(int(np.sum(batch_classes == cls_idx)), 15)
            seen_indices.extend(batch)

        # Every training index appears exactly once per epoch
        self.assertEqual(sorted(seen_indices), list(range(180)))

    def test_sampler_is_deterministic_per_epoch_and_changes_across_epochs(self) -> None:
        labels = np.repeat(np.asarray([0, 1, 2], dtype=np.int64), 32)
        sampler = SectionBalancedBatchSampler(labels, samples_per_section=16, seed=99)

        ep0_first = sampler.generate_epoch_batches(0)
        ep0_repeat = sampler.generate_epoch_batches(0)
        ep1 = sampler.generate_epoch_batches(1)

        for b1, b2 in zip(ep0_first, ep0_repeat, strict=True):
            np.testing.assert_array_equal(b1, b2)
        self.assertFalse(np.array_equal(ep0_first[0], ep1[0]))

    def test_sampler_rejects_protected_roles_and_anomalies(self) -> None:
        labels = np.repeat(np.asarray([0, 1, 2], dtype=np.int64), 10)
        for bad_role in FORBIDDEN_DG_ROLES:
            roles = ["model_train_source_normal"] * 30
            roles[12] = bad_role
            with self.assertRaises(DomainGeneralizationLeakageError):
                SectionBalancedBatchSampler(
                    labels, samples_per_section=5, split_roles=roles
                )

        anom = np.zeros(30, dtype=np.int64)
        anom[5] = 1
        with self.assertRaises(DomainGeneralizationLeakageError):
            SectionBalancedBatchSampler(
                labels, samples_per_section=5, anomaly_labels=anom
            )

    def test_section_center_compactness_loss_tightens_intra_section_clusters(self) -> None:
        torch.manual_seed(20261020)
        loss_fn = SectionCenterCompactnessLoss(
            embedding_dimension=16,
            num_sections=3,
            center_loss_weight=0.2,
            normalize_embeddings=True,
            init_seed=20261020,
        )
        # Learnable embeddings + classifier head to verify gradient flow and cluster tightening
        embeddings = torch.nn.Parameter(torch.randn(30, 16))
        classifier = torch.nn.Linear(16, 3)
        targets = torch.tensor([0] * 10 + [1] * 10 + [2] * 10, dtype=torch.long)

        optimizer = torch.optim.Adam(
            [embeddings, *classifier.parameters(), *loss_fn.parameters()], lr=0.1
        )
        initial_comp = float(loss_fn.compactness_loss(embeddings, targets).item())
        for _ in range(25):
            optimizer.zero_grad()
            logits = classifier(embeddings)
            total_loss, metrics = loss_fn(logits, embeddings, targets)
            self.assertTrue(torch.isfinite(total_loss))
            total_loss.backward()
            optimizer.step()

        final_comp = float(loss_fn.compactness_loss(embeddings, targets).item())
        self.assertLess(final_comp, initial_comp * 0.25)
        self.assertIn("compactness_loss", metrics)
        self.assertIn("cross_entropy_loss", metrics)

    def test_domain_generalization_spec_validation(self) -> None:
        spec = DomainGeneralizationSpec(samples_per_section=16, center_loss_weight=0.05)
        self.assertEqual(spec.batch_size, 48)
        with self.assertRaises(ValueError):
            DomainGeneralizationSpec(samples_per_section=0)
        with self.assertRaises(ValueError):
            DomainGeneralizationSpec(center_loss_weight=-0.1)


if __name__ == "__main__":
    unittest.main()
