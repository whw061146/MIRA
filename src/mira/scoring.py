"""Concurrent scoring through an OpenAI-compatible chat completion API."""

from __future__ import annotations

import asyncio
import os
from dataclasses import dataclass
from typing import Iterable

import aiohttp

from .parsing import parse_scoring_response
from .prompts import build_anchored_messages, build_free_dim_messages


@dataclass(frozen=True)
class ChatClientConfig:
    api_base: str
    model: str
    api_key: str | None = None
    timeout_seconds: int = 600
    max_attempts: int = 8

    @property
    def endpoint(self) -> str:
        return self.api_base.rstrip("/") + "/chat/completions"


class OpenAICompatibleJudge:
    def __init__(self, config: ChatClientConfig):
        self.config = config

    async def score(
        self,
        records: Iterable[dict],
        mode: str,
        anchors_by_group: dict[str, list[dict]] | None = None,
        concurrency: int = 64,
        temperature: float = 0.7,
    ) -> list[dict]:
        semaphore = asyncio.Semaphore(concurrency)
        timeout = aiohttp.ClientTimeout(total=self.config.timeout_seconds)
        headers = {"Content-Type": "application/json"}
        api_key = self.config.api_key or os.getenv("OPENAI_API_KEY")
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        async with aiohttp.ClientSession(timeout=timeout, headers=headers) as session:
            tasks = [
                self._score_one(
                    session,
                    semaphore,
                    record,
                    mode,
                    anchors_by_group or {},
                    temperature,
                )
                for record in records
            ]
            return await asyncio.gather(*tasks)

    async def _score_one(
        self,
        session: aiohttp.ClientSession,
        semaphore: asyncio.Semaphore,
        record: dict,
        mode: str,
        anchors_by_group: dict[str, list[dict]],
        temperature: float,
    ) -> dict:
        if mode == "free":
            messages = build_free_dim_messages(record)
        elif mode == "anchored":
            group = str(record.get("group"))
            if group not in anchors_by_group:
                raise KeyError(f"No anchors found for group {group!r}")
            messages = build_anchored_messages(record, anchors_by_group[group])
        else:
            raise ValueError("mode must be 'free' or 'anchored'")

        payload = {
            "model": self.config.model,
            "messages": messages,
            "temperature": temperature,
        }
        error = None
        for attempt in range(self.config.max_attempts):
            try:
                async with semaphore:
                    async with session.post(self.config.endpoint, json=payload) as response:
                        response.raise_for_status()
                        data = await response.json()
                text = data["choices"][0]["message"]["content"]
                parsed = parse_scoring_response(text)
                if parsed is None:
                    raise ValueError("Fewer than 12 dimension lines were parsed")
                return {**record, **parsed, "parse_ok": True}
            except (aiohttp.ClientError, asyncio.TimeoutError, ValueError, KeyError) as exc:
                error = str(exc)
                if attempt + 1 < self.config.max_attempts:
                    await asyncio.sleep(min(5 * (2**attempt), 120))
        return {**record, "parse_ok": False, "error": error}

