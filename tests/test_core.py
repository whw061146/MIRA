import numpy as np

from mira.discovery import discover_anchors
from mira.grouping import group_sources
from mira.parsing import parse_scoring_response
from mira.reliability import aggregate_scores, build_reliability_mask
from mira.selection import select_records


def test_parse_scoring_response():
    lines = [
        f"[A{i}] Dimension {i}: {i % 10}/10 -- Reason {i}."
        for i in range(1, 16)
    ]
    lines.append("[Overall Score]: 5.0/10")
    parsed = parse_scoring_response("\n".join(lines))
    assert parsed is not None
    assert len(parsed["dims"]) == 15
    assert parsed["overall"] == 5.0


def test_group_sources():
    result = group_sources(
        {
            "a": np.array([[1.0, 0.0], [0.9, 0.1]]),
            "b": np.array([[0.9, 0.1], [1.0, 0.0]]),
            "c": np.array([[0.0, 1.0], [0.1, 0.9]]),
        },
        n_groups=2,
    )
    assert result["assignments"]["a"] == result["assignments"]["b"]
    assert result["assignments"]["a"] != result["assignments"]["c"]


def test_discover_anchors():
    points = [
        {"group": "g", "name": "x", "reason": "x"},
        {"group": "g", "name": "y", "reason": "y"},
        {"group": "g", "name": "z", "reason": "z"},
    ]
    embeddings = np.eye(3)
    anchors = discover_anchors(points, embeddings, anchors_per_group=3)
    assert [anchor["slot"] for anchor in anchors] == ["A1", "A2", "A3"]


def test_reliability_and_aggregation():
    teacher = [
        {
            "id": "1",
            "source": "s",
            "dims": {"A1": {"score": 7}, "A2": {"score": 3}},
        },
        {
            "id": "2",
            "source": "s",
            "dims": {"A1": {"score": 8}, "A2": {"score": 3}},
        },
    ]
    student = [
        {
            "id": "1",
            "source": "s",
            "dims": {"A1": {"score": 7}, "A2": {"score": 7}},
        },
        {
            "id": "2",
            "source": "s",
            "dims": {"A1": {"score": 8}, "A2": {"score": 7}},
        },
    ]
    mask = build_reliability_mask(teacher, student, max_mae=1.0)
    assert mask["s"]["A1"]["reliable"]
    assert not mask["s"]["A2"]["reliable"]
    score = aggregate_scores(student[0], mask["s"], trim_each_side=0)
    assert score == 7.0


def test_group_selection_preserves_groups():
    records = [
        {"id": "a1", "group": "a", "source": "a", "overall": 9, "num_tokens": 5},
        {"id": "a2", "group": "a", "source": "a", "overall": 1, "num_tokens": 5},
        {"id": "b1", "group": "b", "source": "b", "overall": 8, "num_tokens": 5},
        {"id": "b2", "group": "b", "source": "b", "overall": 2, "num_tokens": 5},
    ]
    selected = select_records(records, token_budget=10, granularity="group")
    assert {record["id"] for record in selected} == {"a1", "b1"}

