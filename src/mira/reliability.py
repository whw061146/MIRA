"""Source-conditioned reliability diagnostics and score aggregation."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
from scipy.stats import spearmanr


def build_reliability_mask(
    teacher_records: list[dict],
    student_records: list[dict],
    max_mae: float = 1.0,
    min_spearman: float | None = None,
) -> dict:
    """Estimate one reliability flag for every observed source-slot pair."""
    student_by_id = {str(row["id"]): row for row in student_records}
    values: dict[tuple[str, str], tuple[list[float], list[float]]] = defaultdict(
        lambda: ([], [])
    )
    for teacher in teacher_records:
        student = student_by_id.get(str(teacher["id"]))
        if student is None:
            continue
        source = str(teacher["source"])
        for slot, teacher_dim in teacher.get("dims", {}).items():
            student_dim = student.get("dims", {}).get(slot)
            if student_dim is None:
                continue
            teacher_values, student_values = values[(source, slot)]
            teacher_values.append(float(teacher_dim["score"]))
            student_values.append(float(student_dim["score"]))

    mask: dict[str, dict] = defaultdict(dict)
    for (source, slot), (teacher_values, student_values) in sorted(values.items()):
        teacher_array = np.asarray(teacher_values)
        student_array = np.asarray(student_values)
        mae = float(np.mean(np.abs(teacher_array - student_array)))
        if len(teacher_array) >= 2 and np.std(teacher_array) and np.std(student_array):
            correlation = float(spearmanr(teacher_array, student_array).statistic)
        else:
            correlation = None
        reliable = mae < max_mae
        if min_spearman is not None:
            reliable = reliable and correlation is not None and correlation >= min_spearman
        mask[source][slot] = {
            "reliable": bool(reliable),
            "mae": mae,
            "spearman": correlation,
            "n": int(len(teacher_array)),
        }
    return dict(mask)


def aggregate_scores(
    record: dict,
    source_mask: dict[str, dict] | None = None,
    trim_each_side: int = 1,
) -> float:
    """Compute a trimmed mean over reliable dimensions."""
    source_mask = source_mask or {}
    values = []
    for slot, item in record.get("dims", {}).items():
        metadata = source_mask.get(slot)
        if metadata is not None and not metadata.get("reliable", False):
            continue
        values.append(float(item["score"]))
    if not values:
        raise ValueError(f"No reliable dimensions remain for record {record.get('id')}")
    values.sort()
    trim = trim_each_side if len(values) > 2 * trim_each_side else 0
    if trim:
        values = values[trim:-trim]
    return float(np.mean(values))

