#!/usr/bin/env python3
"""Score records with free or anchored MIRA prompts."""

import argparse
import asyncio
from collections import defaultdict

from mira.io import read_jsonl, write_jsonl
from mira.scoring import ChatClientConfig, OpenAICompatibleJudge


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--mode", choices=["free", "anchored"], required=True)
    parser.add_argument("--anchors")
    parser.add_argument("--api-base", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--concurrency", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.7)
    args = parser.parse_args()

    anchors_by_group: dict[str, list[dict]] = defaultdict(list)
    if args.mode == "anchored":
        if not args.anchors:
            parser.error("--anchors is required in anchored mode")
        for anchor in read_jsonl(args.anchors):
            anchors_by_group[str(anchor["group"])].append(anchor)
        for anchors in anchors_by_group.values():
            anchors.sort(key=lambda item: int(item["slot"].removeprefix("A")))

    judge = OpenAICompatibleJudge(
        ChatClientConfig(api_base=args.api_base, model=args.model)
    )
    results = asyncio.run(
        judge.score(
            list(read_jsonl(args.input)),
            mode=args.mode,
            anchors_by_group=dict(anchors_by_group),
            concurrency=args.concurrency,
            temperature=args.temperature,
        )
    )
    write_jsonl(args.output, results)


if __name__ == "__main__":
    main()

