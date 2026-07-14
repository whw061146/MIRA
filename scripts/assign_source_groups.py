#!/usr/bin/env python3
"""Attach source-group assignments to every record in a JSONL file."""

import argparse

from mira.io import read_json, read_jsonl, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--assignments", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    assignments = read_json(args.assignments)["assignments"]
    output = []
    for record in read_jsonl(args.input):
        source = str(record["source"])
        if source not in assignments:
            raise KeyError(f"No group assignment found for source {source!r}")
        output.append({**record, "group": str(assignments[source])})
    write_jsonl(args.output, output)


if __name__ == "__main__":
    main()
