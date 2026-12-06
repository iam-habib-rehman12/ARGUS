"""Adapt the actual pretrained PANNs embedding layer on source training normals."""

from copy import deepcopy
from dataclasses import dataclass
import hashlib
import math

import torch
from torch import nn
from torch.nn import functional as F

from argus.data.leakage import STRICT_DG, authorize_operation
from argus.models.compact_cnn import SECTION_TO_CLASS


@dataclass(frozen=True)
class SectionAdaptationSpec:
    seed: int
    epochs: int
    batch_size: int
    learning_rate: float
    logit_scale: float
    anchor_weight: float

    def __post_init__(self):
        if (type(self.seed) is not int or not 0 <= self.seed < 2**63
                or any(type(value) is not int or value <= 0 for value in (self.epochs, self.batch_size))
                or any(not math.isfinite(value) or value <= 0
                       for value in (self.learning_rate, self.logit_scale, self.anchor_weight))):
            raise ValueError("Invalid PANNs adaptation recipe")


def layer_sha256(layer: nn.Linear) -> str:
    return hashlib.sha256(b"".join(value.detach().numpy().tobytes() for value in layer.state_dict().values())).hexdigest()


def fit_embedding_layer(pretrained, activations, parent_ids, recordings, policy, spec):
    """Update a copy of the pretrained FC layer using known sections of normal audio."""
    parent_ids = tuple(parent_ids)
    authorization = authorize_operation(
        policy, recordings, operation="model_fitting", protocol_family=STRICT_DG,
        input_file_ids=dict.fromkeys(parent_ids),
    )
    if not isinstance(pretrained, nn.Linear) or pretrained.weight.device.type != "cpu" or any(
        parameter.requires_grad for parameter in pretrained.parameters()
    ):
        raise ValueError("Expected a frozen CPU pretrained embedding layer")
    features = torch.as_tensor(activations, dtype=pretrained.weight.dtype, device="cpu").detach()
    if features.shape != (len(parent_ids), pretrained.in_features) or not torch.isfinite(features).all():
        raise ValueError("Invalid training activations or parent alignment")
    labels = torch.tensor([SECTION_TO_CLASS[recordings[key].section] for key in parent_ids], dtype=torch.long)
    if set(labels.tolist()) != set(SECTION_TO_CLASS.values()):
        raise ValueError("Normal training activations must cover all three sections")

    tuned = deepcopy(pretrained).requires_grad_(True)
    initial_hash = layer_sha256(pretrained)
    with torch.no_grad():
        anchor = F.normalize(pretrained(features).relu(), dim=1)
        means = torch.stack([anchor[labels == section].mean(dim=0) for section in SECTION_TO_CLASS.values()])
        if torch.any(means.norm(dim=1) == 0):
            raise ValueError("Pretrained activations produced a zero section prototype")
        prototypes = F.normalize(means, dim=1)

    def objective(indices):
        embeddings = F.normalize(tuned(features[indices]).relu(), dim=1)
        classification = F.cross_entropy(spec.logit_scale * embeddings @ prototypes.T, labels[indices])
        retention = (embeddings - anchor[indices]).square().sum(dim=1).mean()
        return classification + spec.anchor_weight * retention

    def mean_loss():
        with torch.no_grad():
            batches = torch.arange(len(labels)).split(spec.batch_size)
            return sum(float(objective(batch)) * len(batch) for batch in batches) / len(labels)

    optimizer = torch.optim.Adam(tuned.parameters(), lr=spec.learning_rate)
    generator = torch.Generator().manual_seed(spec.seed)
    losses = [mean_loss()]
    for _ in range(spec.epochs):
        for indices in torch.randperm(len(labels), generator=generator).split(spec.batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = objective(indices)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite PANNs adaptation loss")
            loss.backward()
            optimizer.step()
        losses.append(mean_loss())
    tuned.eval().requires_grad_(False)
    final_hash = layer_sha256(tuned)
    if (layer_sha256(pretrained) != initial_hash or final_hash == initial_hash
            or not all(math.isfinite(loss) for loss in losses)):
        raise ValueError("Pretrained control or adapted layer failed its integrity check")
    return tuned, {
        "authorization": authorization,
        "windows_fit": len(labels),
        "updated_parameter_count": sum(parameter.numel() for parameter in tuned.parameters()),
        "initial_layer_sha256": initial_hash,
        "adapted_layer_sha256": final_hash,
        "objective_by_epoch": losses,
    }
