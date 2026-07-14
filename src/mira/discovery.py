"""Discover group-specific anchor rubrics from judgment-point embeddings."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
from sklearn.cluster import KMeans

from .grouping import l2_normalize


def extract_judgment_points(records: list[dict]) -> list[dict]:
    """Flatten parsed free-dimension judgments in deterministic input order."""
    points = []
    for record in records:
        for slot, item in record.get("dims", {}).items():
            points.append(
                {
                    "record_id": record.get("id"),
                    "source": record.get("source"),
                    "group": record.get("group"),
                    "original_slot": slot,
                    "name": item["name"],
                    "score": item["score"],
                    "reason": item["reason"],
                }
            )
    return points


def discover_anchors(
    judgment_points: list[dict],
    embeddings: np.ndarray,
    anchors_per_group: int = 15,
    random_state: int = 42,
) -> list[dict]:
    """Select the judgment point nearest each group-specific cluster centroid."""
    embeddings = np.asarray(embeddings, dtype=np.float32)
    if len(judgment_points) != len(embeddings):
        raise ValueError("judgment_points and embeddings must be aligned")

    by_group: dict[str, list[int]] = defaultdict(list)
    for index, point in enumerate(judgment_points):
        by_group[str(point["group"])].append(index)

    output: list[dict] = []
    for group, indices in sorted(by_group.items()):
        if len(indices) < anchors_per_group:
            raise ValueError(
                f"Group {group!r} has {len(indices)} points; "
                f"{anchors_per_group} are required"
            )
        matrix = l2_normalize(embeddings[indices])
        model = KMeans(
            n_clusters=anchors_per_group,
            n_init=20,
            random_state=random_state,
        )
        labels = model.fit_predict(matrix)
        group_anchors = []
        for cluster_id in range(anchors_per_group):
            local_indices = np.flatnonzero(labels == cluster_id)
            centroid = model.cluster_centers_[cluster_id]
            distances = np.linalg.norm(matrix[local_indices] - centroid, axis=1)
            local_best = int(local_indices[int(np.argmin(distances))])
            point = dict(judgment_points[indices[local_best]])
            point.update(
                {
                    "group": group,
                    "cluster_id": cluster_id,
                    "cluster_size": int(len(local_indices)),
                }
            )
            group_anchors.append(point)

        # Stable slot ordering follows descending cluster size.
        group_anchors.sort(key=lambda item: (-item["cluster_size"], item["cluster_id"]))
        for slot, anchor in enumerate(group_anchors, start=1):
            anchor["slot"] = f"A{slot}"
            output.append(anchor)
    return output
