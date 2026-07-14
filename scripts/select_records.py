#!/usr/bin/env python3
"""Apply the reliability mask and select records under a token budget."""

import argparse

from mira.io import read_json, read_jsonl, write_jsonl
from mira.reliability import aggregate_scores
from mira.selection import select_records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--mask")
    parser.add_argument(
        "--granularity",
        choices=["global", "group", "source"],
        default="group",
    )
    parser.add_argument("--token-budget", type=int, required=True)
    parser.add_argument("--trim-each-side", type=int, default=1)
    args = parser.parse_args()

    mask = read_json(args.mask) if args.mask else {}
    records = list(read_jsonl(args.input))
    for record in records:
        source = str(record["source"])
        record["overall"] = aggregate_scores(
            record,
            source_mask=mask.get(source, {}),
            trim_each_side=args.trim_each_side,
        )
    selected = select_records(
        records,
        token_budget=args.token_budget,
        granularity=args.granularity,
    )
    write_jsonl(args.output, selected)


if __name__ == "__main__":
    main()

