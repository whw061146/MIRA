"""Parsers for the structured judge and scorer output format."""

from __future__ import annotations

import re


DIMENSION_RE = re.compile(
    r"^\s*\[A(?P<index>\d+)\]\s*"
    r"(?P<name>[^:\n：]+)\s*[:：]\s*"
    r"(?P<score>10|[0-9])(?:\.0)?\s*/\s*10\s*"
    r"(?:--|—|–)\s*(?P<reason>.+?)\s*$",
    re.MULTILINE,
)
OVERALL_RE = re.compile(
    r"\[Overall Score\]\s*[:：]\s*(?P<score>10|[0-9](?:\.\d+)?)\s*/\s*10",
    re.IGNORECASE,
)
RECOMMENDATION_RE = re.compile(
    r"\[Training Recommendation\]\s*[:：]\s*(?P<value>[a-z_]+)",
    re.IGNORECASE,
)
DOMAIN_RE = re.compile(
    r"\[Domain Tag\]\s*[:：]\s*(?P<value>[^\n]+)",
    re.IGNORECASE,
)
BRIEF_RE = re.compile(
    r"\[Brief Assessment\]\s*[:：]\s*(?P<value>.+)",
    re.IGNORECASE | re.DOTALL,
)


def parse_scoring_response(text: str, min_dimensions: int = 12) -> dict | None:
    dims: dict[str, dict] = {}
    for match in DIMENSION_RE.finditer(text):
        slot = f"A{int(match.group('index'))}"
        dims[slot] = {
            "name": match.group("name").strip(),
            "score": int(match.group("score")),
            "reason": match.group("reason").strip(),
        }
    if len(dims) < min_dimensions:
        return None

    overall_match = OVERALL_RE.search(text)
    overall = (
        float(overall_match.group("score"))
        if overall_match
        else sum(item["score"] for item in dims.values()) / len(dims)
    )
    result = {"dims": dims, "overall": round(overall, 3), "raw_response": text}
    optional_patterns = {
        "training_recommendation": RECOMMENDATION_RE,
        "domain_tag": DOMAIN_RE,
        "brief": BRIEF_RE,
    }
    for key, pattern in optional_patterns.items():
        match = pattern.search(text)
        if match:
            result[key] = match.group("value").strip()
    return result

