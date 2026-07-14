#!/usr/bin/env python3
"""Embed source content or free-form judgment points with a local model."""

import argparse

import numpy as np

from mira.discovery import extract_judgment_points
from mira.embedding import (
    SentenceTransformerEmbedder,
    embed_records_by_source,
    judgment_point_text,
)
from mira.io import read_jsonl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--mode", choices=["source", "judgment"], required=True)
    parser.add_argument("--model", default="Qwen/Qwen3-Embedding-4B")
    parser.add_argument("--device")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    records = list(read_jsonl(args.input))
    embedder = SentenceTransformerEmbedder(args.model, device=args.device)
    if args.mode == "source":
        matrices = embed_records_by_source(records, embedder, args.batch_size)
        np.savez_compressed(args.output, **matrices)
    else:
        points = extract_judgment_points(records)
        texts = [judgment_point_text(point) for point in points]
        np.save(args.output, embedder.encode(texts, args.batch_size))


if __name__ == "__main__":
    main()
