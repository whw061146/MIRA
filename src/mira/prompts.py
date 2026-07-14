"""Prompt templates and format-specific record rendering."""

from __future__ import annotations

import json
from typing import Any, Iterable


UTILITY_BANDS = """Training-utility bands:
  0-1  : completely untrainable -- actively harmful if included
  2-3  : not trainable -- major defects
  4-5  : passable -- usable only in bulk, low signal
  6-7  : trainable -- meets the quality bar for inclusion
  8-10 : strongly recommended -- high-value exemplar
         (10 = near-perfect, rare)"""

CALIBRATION_RULES = """Calibration rules:
- A score of 10 means "could not be meaningfully improved"; use it sparingly.
- If a dimension has any notable weakness, cap it at 7.
- If a dimension is merely acceptable, score 4-5 rather than 6+.
- Use the full range; do not cluster every dimension near the top."""

FREE_DIM_SYSTEM = f"""You are a world-class data quality evaluator for AI
training datasets. Evaluate each record on 15 dimensions that YOU select as
most relevant for that kind of content. Score each dimension on a 0-10 integer
scale.

{UTILITY_BANDS}

Be strict. Most samples should fall in the middle bands. Reserve 9-10 for truly
exceptional samples and 0-1 for completely broken samples."""

FREE_DIM_USER = """Evaluate the following training sample. Choose 15 specific
quality dimensions that are most critical for judging this kind of data.

---
# Source: {source}
# Domain: {domain}

# Content
{content}
---

{utility_bands}

{calibration_rules}

## Part A -- 15 Self-defined Quality Dimensions
For each dimension, provide its name, a 0-10 integer score, and a one-sentence
justification.

Format strictly:
[A1]  <Dimension Name>: <score>/10 -- <justification>
...
[A15] <Dimension Name>: <score>/10 -- <justification>

## Part B -- Summary
[Overall Score]: <average of A1-A15, rounded to 1 decimal>/10
[Training Recommendation]: <untrainable | not_trainable | passable |
                            trainable | strongly_recommended>
[Domain Tag]: <one short label>
[Brief Assessment]: <2-3 sentences summarizing strengths and weaknesses>"""

ANCHORED_SYSTEM = f"""You are a world-class data quality evaluator for AI
training datasets. Score every provided dimension strictly on a 0-10 integer
scale.

{UTILITY_BANDS}

Be strict. Most samples should fall in the middle bands. Reserve 9-10 for truly
exceptional samples and 0-1 for completely broken samples.

{{calibration_section}}"""

ANCHORED_USER = """Evaluate the following training sample on exactly the fixed
quality dimensions defined for its data group.

---
# Source: {source}
# Domain: {domain}

# Content
{content}
---

{utility_bands}

{calibration_rules}

## Part A -- Fixed Dimensions (Group {group})
Score each dimension from 0 to 10 and provide a one-sentence justification.

{dimension_lines}

## Part B -- Summary
[Overall Score]: <average of all dimensions, rounded to 1 decimal>/10
[Training Recommendation]: <untrainable | not_trainable | passable |
                            trainable | strongly_recommended>
[Domain Tag]: <one short label>
[Brief Assessment]: <2-3 sentences summarizing strengths and weaknesses>"""


def render_record(record: dict) -> str:
    """Render text, QA, or agent records into a stable judge input."""
    record_format = record.get("format", "text")
    if record_format == "text":
        return str(record.get("content") or record.get("text") or "")
    if record_format == "qa":
        parts = [f"## User\n{record.get('query', '')}"]
        if record.get("think"):
            parts.append(f"## Reasoning\n{record['think']}")
        parts.append(f"## Assistant\n{record.get('response', '')}")
        return "\n\n".join(parts)
    if record_format == "agent":
        return _render_agent(record.get("messages", []), record.get("tools", []))
    raise ValueError(f"Unsupported record format: {record_format}")


def _render_agent(messages: Iterable[dict], tools: Iterable[dict]) -> str:
    lines: list[str] = []
    tools = list(tools)
    if tools:
        lines.append("## Available Tools")
        lines.append(json.dumps(tools, ensure_ascii=False, indent=2))
    lines.append("## Trajectory")
    for message in messages:
        role = message.get("role", "unknown")
        content = message.get("content")
        if content:
            lines.append(f"[{role}] {content}")
        for call in message.get("tool_calls") or []:
            function = call.get("function", call)
            lines.append(
                f"[{role} -> tool] {function.get('name', '')}"
                f"({function.get('arguments', '')})"
            )
    return "\n".join(lines)


def build_free_dim_messages(record: dict) -> list[dict]:
    user = FREE_DIM_USER.format(
        source=record.get("source", "unknown"),
        domain=record.get("domain", record.get("format", "unknown")),
        content=render_record(record),
        utility_bands=UTILITY_BANDS,
        calibration_rules=CALIBRATION_RULES,
    )
    return [
        {"role": "system", "content": FREE_DIM_SYSTEM},
        {"role": "user", "content": user},
    ]


def build_anchored_messages(record: dict, anchors: list[dict]) -> list[dict]:
    if not anchors:
        raise ValueError("At least one anchor is required")
    dimension_lines = "\n".join(
        f"[A{index}] {anchor['name']}: <score>/10 -- <justification>"
        for index, anchor in enumerate(anchors, start=1)
    )
    references = []
    for index, anchor in enumerate(anchors[:12], start=1):
        reason = anchor.get("reason", "No calibration example provided.")
        score = anchor.get("score", 5)
        references.append(f"[A{index}] {anchor['name']}: {score}/10 -- {reason}")
    calibration = "Calibration references:\n" + "\n".join(references)
    system = ANCHORED_SYSTEM.format(calibration_section=calibration)
    user = ANCHORED_USER.format(
        source=record.get("source", "unknown"),
        domain=record.get("domain", record.get("format", "unknown")),
        content=render_record(record),
        group=record.get("group", "unknown"),
        utility_bands=UTILITY_BANDS,
        calibration_rules=CALIBRATION_RULES,
        dimension_lines=dimension_lines,
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]

