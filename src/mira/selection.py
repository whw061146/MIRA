"""Global, group-wise, and source-wise token-budget selection."""

from __future__ import annotations

from collections import defaultdict


def _proportional_budgets(
    records: list[dict],
    key: str,
    total_budget: int,
) -> dict[str, int]:
    totals: dict[str, int] = defaultdict(int)
    for record in records:
        totals[str(record[key])] += int(record.get("num_tokens", 1))
    denominator = sum(totals.values())
    if denominator <= 0:
        raise ValueError("The input token total must be positive")
    budgets = {
        name: int(total_budget * count / denominator)
        for name, count in totals.items()
    }
    remainder = total_budget - sum(budgets.values())
    for name in sorted(budgets, key=totals.get, reverse=True):
        if remainder <= 0:
            break
        budgets[name] += 1
        remainder -= 1
    return budgets


def _take_under_budget(records: list[dict], budget: int) -> list[dict]:
    selected = []
    consumed = 0
    for record in sorted(
        records,
        key=lambda row: (-float(row["overall"]), str(row.get("id", ""))),
    ):
        tokens = int(record.get("num_tokens", 1))
        if consumed + tokens > budget:
            continue
        selected.append(record)
        consumed += tokens
    return selected


def select_records(
    records: list[dict],
    token_budget: int,
    granularity: str = "group",
    explicit_budgets: dict[str, int] | None = None,
) -> list[dict]:
    """Select the highest-scoring records under a matched token budget."""
    if granularity == "global":
        return _take_under_budget(records, token_budget)
    if granularity not in {"group", "source"}:
        raise ValueError("granularity must be global, group, or source")

    key = granularity
    budgets = explicit_budgets or _proportional_budgets(records, key, token_budget)
    buckets: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        buckets[str(record[key])].append(record)

    selected = []
    for name, bucket in buckets.items():
        if name not in budgets:
            raise KeyError(f"No token budget provided for {key}={name!r}")
        selected.extend(_take_under_budget(bucket, budgets[name]))
    return selected

