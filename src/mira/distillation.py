"""Build structured supervised examples from anchored teacher labels."""

from __future__ import annotations

from .prompts import build_anchored_messages


def render_teacher_output(score_record: dict) -> str:
    lines = []
    for slot in sorted(
        score_record["dims"],
        key=lambda value: int(value.removeprefix("A")),
    ):
        item = score_record["dims"][slot]
        lines.append(
            f"[{slot}] {item['name']}: {item['score']}/10 -- {item['reason']}"
        )
    lines.extend(
        [
            f"[Overall Score]: {score_record['overall']:.1f}/10",
            "[Training Recommendation]: "
            + score_record.get("training_recommendation", "trainable"),
            "[Domain Tag]: " + score_record.get("domain_tag", "unknown"),
            "[Brief Assessment]: " + score_record.get("brief", ""),
        ]
    )
    return "\n".join(lines)


def build_distillation_example(
    record: dict,
    score_record: dict,
    anchors: list[dict],
) -> dict:
    messages = build_anchored_messages(record, anchors)
    messages.append({"role": "assistant", "content": render_teacher_output(score_record)})
    return {
        "id": record.get("id"),
        "source": record.get("source"),
        "group": record.get("group"),
        "messages": messages,
    }

