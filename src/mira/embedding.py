"""Optional local text embedding support."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from .prompts import render_record


class SentenceTransformerEmbedder:
    """Thin wrapper that keeps the embedding dependency optional."""

    def __init__(
        self,
        model_name: str,
        device: str | None = None,
        trust_remote_code: bool = True,
    ) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "Install local embedding support with: "
                "python -m pip install -e '.[embedding]'"
            ) from exc
        self.model = SentenceTransformer(
            model_name,
            device=device,
            trust_remote_code=trust_remote_code,
        )

    def encode(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        return np.asarray(
            self.model.encode(
                texts,
                batch_size=batch_size,
                show_progress_bar=True,
                convert_to_numpy=True,
                normalize_embeddings=False,
            ),
            dtype=np.float32,
        )


def embed_records_by_source(
    records: list[dict],
    embedder: SentenceTransformerEmbedder,
    batch_size: int = 32,
) -> dict[str, np.ndarray]:
    """Embed record content and return one aligned matrix per source."""
    by_source: dict[str, list[str]] = defaultdict(list)
    for record in records:
        by_source[str(record["source"])].append(render_record(record))
    return {
        source: embedder.encode(texts, batch_size=batch_size)
        for source, texts in sorted(by_source.items())
    }


def judgment_point_text(point: dict) -> str:
    """Render the exact text used to embed a free-form judgment point."""
    return f"{point['name']}: {point['reason']}"
