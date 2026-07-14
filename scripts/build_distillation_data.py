#!/usr/bin/env python3
"""Join records with anchored teacher scores and emit ShareGPT examples."""

import argparse
from collections import defaultdict

from mira.distillation import build_distillation_example
from mira.io import read_jsonl, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", required=True)
    parser.add_argument("--scores", required=True)
    parser.add_argument("--anchors", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    scores = {str(row["id"]): row for row in read_jsonl(args.scores)}
    anchors_by_group: dict[str, list[dict]] = defaultdict(list)
    for anchor in read_jsonl(args.anchors):
        anchors_by_group[str(anchor["group"])].append(anchor)
    for anchors in anchors_by_group.values():
        anchors.sort(key=lambda item: int(item["slot"].removeprefix("A")))

    output = []
    for record in read_jsonl(args.records):
        score = scores.get(str(record["id"]))
        if score is None:
            continue
        group = str(record["group"])
        output.append(
            build_distillation_example(record, score, anchors_by_group[group])
        )
    write_jsonl(args.output, output)


if __name__ == "__main__":
    main()

