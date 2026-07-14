#!/usr/bin/env python3
"""Cluster sources from an NPZ mapping source names to embedding matrices."""

import argparse

import numpy as np

from mira.grouping import group_sources
from mira.io import write_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--embeddings", required=True)
    parser.add_argument("--groups", required=True, type=int)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    archive = np.load(args.embeddings)
    result = group_sources(
        {name: archive[name] for name in archive.files},
        n_groups=args.groups,
        random_state=args.seed,
    )
    write_json(args.output, result)


if __name__ == "__main__":
    main()

