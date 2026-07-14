#!/usr/bin/env python3
"""Build a source-by-dimension reliability mask from held-out predictions."""

import argparse

from mira.io import read_jsonl, write_json
from mira.reliability import build_reliability_mask


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--teacher", required=True)
    parser.add_argument("--student", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-mae", type=float, default=1.0)
    parser.add_argument("--min-spearman", type=float)
    args = parser.parse_args()

    mask = build_reliability_mask(
        list(read_jsonl(args.teacher)),
        list(read_jsonl(args.student)),
        max_mae=args.max_mae,
        min_spearman=args.min_spearman,
    )
    write_json(args.output, mask)


if __name__ == "__main__":
    main()

