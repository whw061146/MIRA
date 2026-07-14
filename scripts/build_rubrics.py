#!/usr/bin/env python3
"""Cluster free-form judgment points and write group-specific anchors."""

import argparse

import numpy as np

from mira.discovery import discover_anchors, extract_judgment_points
from mira.io import read_jsonl, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--judgments", required=True)
    parser.add_argument("--embeddings", required=True)
    parser.add_argument("--anchors-per-group", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    points = extract_judgment_points(list(read_jsonl(args.judgments)))
    embeddings = np.load(args.embeddings)
    anchors = discover_anchors(
        points,
        embeddings,
        anchors_per_group=args.anchors_per_group,
        random_state=args.seed,
    )
    write_jsonl(args.output, anchors)


if __name__ == "__main__":
    main()
