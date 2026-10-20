"""Domain-generalisation mechanisms for Proposed Model P (PSD §20, Group C, ER-07).

Provides two lightweight, stable domain-generalisation building blocks tailored for
low-class-count machine section encoders (3 sections: `00`, `01`, `02`):

1. `SectionBalancedBatchSampler`:
   Deterministic epoch-seeded mini-batch sampler that guarantees every mini-batch
   contains an exact equal number of training windows from each machine section
   (`samples_per_section * num_sections`), preventing batch-level section imbalance
   and stabilizing BatchNorm statistics across sections.
2. `SectionCenterCompactnessLoss`:
   Learnable section centroids `c_s in R^D` that penalize intra-section normal
   embedding variance via squared Euclidean distance:
       L_compact = (1 / B) * sum_{i=1}^B || z_i - c_{y_i} ||_2^2
   Combined with section classification cross-entropy:
       L_total = L_CE(logits, y) + center_weight * L_compact(embeddings, y)

All functions enforce the Zero-Leakage Data Governance Protocol (§14, §15):
only `model_train_source_normal` normal records may enter sampler construction
or compactness loss optimization.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import math
from typing import Any, Iterator, Mapping, Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from argus.models.compact_cnn import SECTION_TO_CLASS, SECTIONS


ALLOWED_DG_TRAIN_ROLE = "model_train_source_normal"
FORBIDDEN_DG_ROLES = frozenset(
    {
        "model_selection_source",
        "threshold_calibration_source",
        "normal_validation_source",
        "reserved_target_adaptation_normal",
        "final_source_test",
        "final_target_test",
    }
)


class DomainGeneralizationLeakageError(ValueError):
    """Raised when non-training or anomalous samples enter DG training components."""


@dataclass(frozen=True)
class DomainGeneralizationSpec:
    """Configuration contract for Proposed Model P domain-generalisation training."""

    samples_per_section: int = 16
    center_loss_weight: float = 0.05
    embedding_dimension: int = 128
    num_sections: int = 3
    normalize_embeddings_for_center: bool = True

    def __post_init__(self) -> None:
        if self.samples_per_section <= 0:
            raise ValueError("samples_per_section must be positive")
        if not math.isfinite(self.center_loss_weight) or self.center_loss_weight < 0.0:
            raise ValueError("center_loss_weight must be finite and non-negative")
        if self.embedding_dimension <= 0:
            raise ValueError("embedding_dimension must be positive")
        if self.num_sections != len(SECTIONS):
            raise ValueError(f"num_sections must equal {len(SECTIONS)}")

    @property
    def batch_size(self) -> int:
        return int(self.samples_per_section * self.num_sections)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["batch_size"] = self.batch_size
        return payload


class SectionBalancedBatchSampler:
    """Deterministic section-balanced mini-batch sampler for `model_train_source_normal`.

    Guarantees that every yielded batch of indices has exact length
    `samples_per_section * 3` with exactly `samples_per_section` items from
    Section `00` (class 0), Section `01` (class 1), and Section `02` (class 2).
    """

    def __init__(
        self,
        section_class_labels: Sequence[int] | np.ndarray,
        *,
        samples_per_section: int = 16,
        seed: int = 22082026,
        split_roles: Sequence[str] | None = None,
        anomaly_labels: Sequence[int] | np.ndarray | None = None,
        drop_last: bool = False,
    ) -> None:
        if samples_per_section <= 0:
            raise ValueError("samples_per_section must be a positive integer")
        labels = np.asarray(section_class_labels, dtype=np.int64)
        if labels.ndim != 1 or labels.size == 0:
            raise ValueError("section_class_labels must be a non-empty 1D array")

        if split_roles is not None:
            if len(split_roles) != labels.size:
                raise ValueError("split_roles length must match section_class_labels")
            for idx, role in enumerate(split_roles):
                if role != ALLOWED_DG_TRAIN_ROLE or role in FORBIDDEN_DG_ROLES:
                    raise DomainGeneralizationLeakageError(
                        f"Forbidden split role {role!r} at index {idx} in "
                        f"SectionBalancedBatchSampler; only {ALLOWED_DG_TRAIN_ROLE!r} is permitted."
                    )

        if anomaly_labels is not None:
            anom = np.asarray(anomaly_labels, dtype=np.int64)
            if anom.shape != labels.shape:
                raise ValueError("anomaly_labels shape must match section_class_labels")
            if np.any(anom != 0):
                raise DomainGeneralizationLeakageError(
                    "Anomalous samples (label != 0) are prohibited in SectionBalancedBatchSampler."
                )

        expected_classes = tuple(sorted(SECTION_TO_CLASS.values()))
        observed_classes = tuple(sorted(int(c) for c in np.unique(labels)))
        if observed_classes != expected_classes:
            raise ValueError(
                f"Expected all section class indices {expected_classes}, got {observed_classes}"
            )

        indices_by_class: dict[int, np.ndarray] = {}
        counts: set[int] = set()
        for cls_idx in expected_classes:
            cls_indices = np.flatnonzero(labels == cls_idx).astype(np.int64)
            if cls_indices.size < samples_per_section:
                raise ValueError(
                    f"Section class {cls_idx} has only {cls_indices.size} samples, "
                    f"fewer than samples_per_section={samples_per_section}"
                )
            indices_by_class[cls_idx] = cls_indices
            counts.add(int(cls_indices.size))

        if len(counts) != 1:
            raise ValueError(
                f"SectionBalancedBatchSampler requires equal per-section training counts, "
                f"got {[indices_by_class[c].size for c in expected_classes]}"
            )

        self.samples_per_section = int(samples_per_section)
        self.num_sections = len(expected_classes)
        self.batch_size = self.samples_per_section * self.num_sections
        self.seed = int(seed)
        self.drop_last = bool(drop_last)
        self._indices_by_class = indices_by_class
        self._per_section_count = next(iter(counts))
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        if epoch < 0:
            raise ValueError("epoch must be non-negative")
        self.epoch = int(epoch)

    def __len__(self) -> int:
        if self.drop_last:
            return self._per_section_count // self.samples_per_section
        return math.ceil(self._per_section_count / self.samples_per_section)

    def _epoch_rng(self, epoch: int, class_index: int) -> np.random.Generator:
        material = f"dg_balanced_sampler\0{self.seed}\0{epoch}\0{class_index}".encode("utf-8")
        digest = hashlib.sha256(material).digest()
        return np.random.Generator(np.random.PCG64(int.from_bytes(digest[:16], "little")))

    def generate_epoch_batches(self, epoch: int | None = None) -> tuple[np.ndarray, ...]:
        """Return deterministic balanced mini-batch index arrays for `epoch`."""
        active_epoch = self.epoch if epoch is None else int(epoch)
        if active_epoch < 0:
            raise ValueError("epoch must be non-negative")

        shuffled_by_class: dict[int, np.ndarray] = {}
        for cls_idx, base_indices in sorted(self._indices_by_class.items()):
            rng = self._epoch_rng(active_epoch, cls_idx)
            perm = rng.permutation(base_indices.size)
            shuffled_by_class[cls_idx] = base_indices[perm]

        num_batches = len(self)
        batches: list[np.ndarray] = []
        for batch_idx in range(num_batches):
            start = batch_idx * self.samples_per_section
            end = min(start + self.samples_per_section, self._per_section_count)
            if end <= start:
                break
            if self.drop_last and (end - start) < self.samples_per_section:
                break
            # Interleave section slices deterministically so every section has equal representation
            slices = [
                shuffled_by_class[cls_idx][start:end]
                for cls_idx in sorted(shuffled_by_class)
            ]
            batch = np.concatenate(slices, axis=0).astype(np.int64)
            batches.append(batch)
        return tuple(batches)

    def __iter__(self) -> Iterator[list[int]]:
        for batch in self.generate_epoch_batches(self.epoch):
            yield batch.tolist()


class SectionCenterCompactnessLoss(nn.Module):
    """Intra-section normal embedding compactness regularizer (Center Loss variant).

    Maintains learnable section centers `centers` of shape `(num_sections, embedding_dimension)`
    and computes the mean squared Euclidean distance between each sample's (optionally
    L2-normalized) embedding and its ground-truth normal section centroid.
    """

    def __init__(
        self,
        embedding_dimension: int = 128,
        num_sections: int = 3,
        *,
        center_loss_weight: float = 0.05,
        normalize_embeddings: bool = True,
        init_seed: int = 22082026,
    ) -> None:
        super().__init__()
        if embedding_dimension <= 0:
            raise ValueError("embedding_dimension must be positive")
        if num_sections <= 0:
            raise ValueError("num_sections must be positive")
        if not math.isfinite(center_loss_weight) or center_loss_weight < 0.0:
            raise ValueError("center_loss_weight must be finite and non-negative")

        self.embedding_dimension = int(embedding_dimension)
        self.num_sections = int(num_sections)
        self.center_loss_weight = float(center_loss_weight)
        self.normalize_embeddings = bool(normalize_embeddings)

        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(init_seed))
        initial_centers = torch.randn(
            (self.num_sections, self.embedding_dimension),
            generator=gen,
            dtype=torch.float32,
        )
        initial_centers = F.normalize(initial_centers, p=2.0, dim=1)
        self.centers = nn.Parameter(initial_centers)

    def compactness_loss(
        self,
        embeddings: torch.Tensor,
        section_targets: torch.Tensor,
    ) -> torch.Tensor:
        """Compute intra-section center compactness loss on a mini-batch."""
        if embeddings.ndim != 2 or embeddings.shape[1] != self.embedding_dimension:
            raise ValueError(
                f"Expected embeddings of shape (B, {self.embedding_dimension}), "
                f"got {tuple(embeddings.shape)}"
            )
        if section_targets.ndim != 1 or section_targets.shape[0] != embeddings.shape[0]:
            raise ValueError("section_targets must be a 1D tensor matching batch size")
        if torch.any((section_targets < 0) | (section_targets >= self.num_sections)):
            raise ValueError("section_targets contains out-of-range section class indices")

        if self.normalize_embeddings:
            emb = F.normalize(embeddings, p=2.0, dim=1, eps=1.0e-8)
            target_centers = F.normalize(self.centers, p=2.0, dim=1, eps=1.0e-8)[
                section_targets
            ]
        else:
            emb = embeddings
            target_centers = self.centers[section_targets]

        squared_distances = torch.sum((emb - target_centers) ** 2, dim=1)
        return torch.mean(squared_distances)

    def forward(
        self,
        logits: torch.Tensor,
        embeddings: torch.Tensor,
        section_targets: torch.Tensor,
    ) -> tuple[torch.Tensor, Mapping[str, float]]:
        """Compute combined `(total_loss, metrics_dict)` for joint CE + compactness training."""
        ce_loss = F.cross_entropy(logits, section_targets)
        comp_loss = self.compactness_loss(embeddings, section_targets)
        total_loss = ce_loss + self.center_loss_weight * comp_loss
        return total_loss, {
            "cross_entropy_loss": float(ce_loss.detach().cpu().item()),
            "compactness_loss": float(comp_loss.detach().cpu().item()),
            "total_loss": float(total_loss.detach().cpu().item()),
        }


__all__ = [
    "ALLOWED_DG_TRAIN_ROLE",
    "DomainGeneralizationLeakageError",
    "DomainGeneralizationSpec",
    "FORBIDDEN_DG_ROLES",
    "SectionBalancedBatchSampler",
    "SectionCenterCompactnessLoss",
]
