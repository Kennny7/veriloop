"""Dense embedding providers: Ollama, OpenAI-compatible, SentenceTransformers, or hash fallback."""

from __future__ import annotations

import hashlib
import math
import re
from typing import Any

import httpx
import numpy as np

from veriloop.config import Settings
from veriloop.logging_setup import get_logger

logger = get_logger("veriloop.embeddings")


def _deterministic_hash_embed(text: str, dim: int) -> list[float]:
    """Deterministic unit-normalized bag-of-ngrams hash embedding for offline CI/tests."""
    vec = np.zeros(dim, dtype=np.float32)
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    if not tokens:
        return vec.tolist()
    features = list(tokens)
    for i in range(len(tokens) - 1):
        features.append(f"{tokens[i]}_{tokens[i + 1]}")
    for feat in features:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(digest[:4], "little") % dim
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        vec[idx] += sign
    norm = float(np.linalg.norm(vec))
    if norm > 0:
        vec /= norm
    return vec.tolist()


class EmbeddingClient:
    """Produces dense vectors with graceful degradation to hash vectors when offline."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.provider = settings.embedding_provider.lower()
        self.model = settings.embedding_model
        self.base_url = settings.embedding_base_url.rstrip("/")
        self.dim = settings.embedding_dim
        self.active_backend = self.provider
        self._st_model: Any = None

    def _embed_ollama(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        chunk_size = 32
        with httpx.Client(timeout=60.0) as client:
            for i in range(0, len(texts), chunk_size):
                batch = texts[i : i + chunk_size]
                resp = client.post(
                    f"{self.base_url}/api/embed",
                    json={"model": self.model, "input": batch},
                )
                if resp.status_code == 404:
                    # Fallback for legacy Ollama versions lacking /api/embed.
                    for text in batch:
                        r2 = client.post(
                            f"{self.base_url}/api/embeddings",
                            json={"model": self.model, "prompt": text},
                        )
                        r2.raise_for_status()
                        emb = r2.json().get("embedding")
                        if not emb:
                            raise ValueError("Ollama returned empty embedding")
                        vectors.append(self._fit_dim([float(x) for x in emb]))
                    continue
                resp.raise_for_status()
                embs = resp.json().get("embeddings") or []
                if len(embs) != len(batch):
                    raise ValueError("Ollama returned mismatched batch embedding count")
                vectors.extend(self._fit_dim([float(x) for x in e]) for e in embs)
        return vectors

    def _embed_openai(self, texts: list[str]) -> list[list[float]]:
        headers = {"Content-Type": "application/json"}
        if self.settings.embedding_api_key:
            headers["Authorization"] = f"Bearer {self.settings.embedding_api_key}"
        with httpx.Client(timeout=30.0) as client:
            resp = client.post(
                f"{self.base_url}/embeddings",
                headers=headers,
                json={"model": self.model, "input": texts},
            )
            resp.raise_for_status()
            data = resp.json().get("data", [])
            return [self._fit_dim([float(x) for x in item["embedding"]]) for item in data]

    def _embed_st(self, texts: list[str]) -> list[list[float]]:
        if self._st_model is None:
            from sentence_transformers import SentenceTransformer

            self._st_model = SentenceTransformer(self.model)
        embs = self._st_model.encode(texts, normalize_embeddings=True)
        return [self._fit_dim([float(x) for x in row]) for row in embs]

    def _fit_dim(self, vec: list[float]) -> list[float]:
        if len(vec) == self.dim:
            norm = math.sqrt(sum(v * v for v in vec))
            return [v / norm for v in vec] if norm > 0 else vec
        if len(vec) > self.dim:
            trimmed = vec[: self.dim]
        else:
            trimmed = vec + [0.0] * (self.dim - len(vec))
        norm = math.sqrt(sum(v * v for v in trimmed))
        return [v / norm for v in trimmed] if norm > 0 else trimmed

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        if self.provider == "hash":
            self.active_backend = "hash"
            return [_deterministic_hash_embed(t, self.dim) for t in texts]
        try:
            if self.provider == "ollama":
                res = self._embed_ollama(texts)
                self.active_backend = f"ollama:{self.model}"
                return res
            if self.provider == "openai":
                res = self._embed_openai(texts)
                self.active_backend = f"openai:{self.model}"
                return res
            if self.provider == "sentence-transformers":
                res = self._embed_st(texts)
                self.active_backend = f"st:{self.model}"
                return res
        except Exception as exc:
            logger.warning(
                "embedding_provider_fallback",
                provider=self.provider,
                error=str(exc),
                fallback="hash",
            )
        self.active_backend = "hash-fallback"
        return [_deterministic_hash_embed(t, self.dim) for t in texts]

    def embed_query(self, query: str) -> list[float]:
        return self.embed_texts([query])[0]
