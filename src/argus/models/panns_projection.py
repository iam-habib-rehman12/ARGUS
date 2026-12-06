"""Normal-only linear adaptation of frozen PANNs embeddings."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from sklearn.decomposition import PCA

from argus.data.leakage import LeakageSpec, RecordingIdentity, STRICT_DG, authorize_operation


@dataclass(frozen=True)
class PannsProjection:
    mean: np.ndarray
    weights: np.ndarray
    explained_variance_ratio: float

    def transform(self, embeddings: np.ndarray) -> np.ndarray:
        matrix = _finite_matrix(embeddings)
        if matrix.shape[1] != self.mean.size:
            raise ValueError("Embedding width differs from the fitted PANNs projection")
        return (matrix - self.mean) @ self.weights.T


def _finite_matrix(embeddings: np.ndarray) -> np.ndarray:
    matrix = np.asarray(embeddings, dtype=np.float64)
    if matrix.ndim != 2 or not matrix.size or not np.isfinite(matrix).all():
        raise ValueError("Embeddings must be a nonempty finite matrix")
    return matrix


def fit_panns_projection(
    embeddings: np.ndarray,
    parent_ids: Sequence[str],
    recordings: Mapping[str, RecordingIdentity],
    policy: LeakageSpec,
    *,
    dimension: int,
) -> tuple[PannsProjection, Mapping[str, object]]:
    """Fit a centered unwhitened PCA projection to authorized training windows."""
    parents = tuple(parent_ids)
    authorization = authorize_operation(
        policy, recordings, operation="feature_transform_fitting",
        protocol_family=STRICT_DG, input_file_ids=dict.fromkeys(parents),
    )
    matrix = _finite_matrix(embeddings)
    row_count, width = matrix.shape
    if row_count != len(parents):
        raise ValueError("Each training embedding needs an aligned parent ID")
    if type(dimension) is not int or not 0 < dimension < min(row_count, width):
        raise ValueError("Projection dimension must be smaller than the row count and embedding width")

    fitted = PCA(n_components=dimension, svd_solver="full", whiten=False).fit(matrix)
    if not np.isfinite(fitted.explained_variance_ratio_).all():
        raise ValueError("Training embeddings have invalid variance")
    singular_values = fitted.singular_values_
    tolerance = np.finfo(matrix.dtype).eps * max(matrix.shape) * singular_values[0]
    if singular_values[-1] <= tolerance:
        raise ValueError("Training embeddings have insufficient rank for the selected dimension")
    mean = fitted.mean_.copy()
    weights = fitted.components_.copy()
    mean.setflags(write=False)
    weights.setflags(write=False)
    return (
        PannsProjection(mean, weights, float(fitted.explained_variance_ratio_.sum())),
        authorization,
    )
