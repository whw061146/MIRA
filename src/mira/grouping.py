"""Source-level grouping based on mean content embeddings."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from sklearn.cluster import KMeans


def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.clip(norms, 1e-12, None)


def group_sources(
    source_embeddings: Mapping[str, np.ndarray],
    n_groups: int,
    random_state: int = 42,
) -> dict:
    """Cluster sources by their L2-normalized mean content embedding."""
    if len(source_embeddings) < n_groups:
        raise ValueError("n_groups cannot exceed the number of sources")
    sources = sorted(source_embeddings)
    means = []
    for source in sources:
        values = np.asarray(source_embeddings[source], dtype=np.float32)
        if values.ndim != 2 or len(values) == 0:
            raise ValueError(f"{source!r} must contain a non-empty 2D array")
        means.append(values.mean(axis=0))
    matrix = l2_normalize(np.stack(means))
    model = KMeans(n_clusters=n_groups, n_init=20, random_state=random_state)
    labels = model.fit_predict(matrix)

    assignments = {source: int(label) for source, label in zip(sources, labels)}
    similarity = matrix @ matrix.T
    groups = {}
    for label in range(n_groups):
        members = [source for source in sources if assignments[source] == label]
        indices = [sources.index(source) for source in members]
        if len(indices) <= 1:
            mean_similarity = 1.0
        else:
            block = similarity[np.ix_(indices, indices)]
            mean_similarity = float((block.sum() - len(indices)) / (len(indices) ** 2 - len(indices)))
        groups[str(label)] = {
            "sources": members,
            "mean_pairwise_cosine_similarity": mean_similarity,
        }
    return {
        "assignments": assignments,
        "groups": groups,
        "centroids": model.cluster_centers_.tolist(),
    }

