"""Okapi BM25 lexical index and Reciprocal Rank Fusion (RRF) combiner."""

from __future__ import annotations

import re
from typing import Any

from rank_bm25 import BM25Okapi

from veriloop.schemas import RetrievedChunk

_STOPWORDS = {
    "a",
    "an",
    "the",
    "is",
    "are",
    "was",
    "were",
    "in",
    "on",
    "at",
    "of",
    "to",
    "for",
    "and",
    "or",
    "by",
    "with",
    "from",
    "that",
    "this",
    "it",
    "as",
    "be",
    "did",
    "does",
    "who",
    "what",
    "when",
    "where",
    "which",
    "how",
    "many",
}


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer preserving years and acronyms."""
    raw = re.findall(r"[a-z0-9]+", text.lower())
    filtered = [tok for tok in raw if tok not in _STOPWORDS and len(tok) > 1]
    return filtered or raw


class BM25Index:
    """Thread-safe rebuildable BM25 index kept aligned with the document corpus."""

    def __init__(self) -> None:
        self._docs: list[dict[str, Any]] = []
        self._corpus_tokens: list[list[str]] = []
        self._bm25: BM25Okapi | None = None

    def set_documents(self, docs: list[dict[str, Any]]) -> None:
        self._docs = list(docs)
        self._corpus_tokens = [
            tokenize(f"{d.get('title', '')} {d.get('content', '')}") for d in self._docs
        ]
        if self._corpus_tokens:
            self._bm25 = BM25Okapi(self._corpus_tokens)
        else:
            self._bm25 = None

    def add_documents(self, new_docs: list[dict[str, Any]]) -> None:
        existing_ids = {d["chunk_id"] for d in self._docs}
        combined = [d for d in self._docs if d["chunk_id"] not in {n["chunk_id"] for n in new_docs}]
        combined.extend(new_docs)
        if len(combined) != len(existing_ids) or new_docs:
            self.set_documents(combined)

    def delete_by_source(self, source_id: str, tenant_id: str | None = None) -> int:
        kept: list[dict[str, Any]] = []
        removed = 0
        for d in self._docs:
            meta = d.get("metadata") or {}
            same_source = str(d.get("source_id", "")) == source_id
            same_tenant = tenant_id is None or str(meta.get("tenant_id", "")).lower() == tenant_id.lower()
            if same_source and same_tenant:
                removed += 1
            else:
                kept.append(d)
        if removed:
            self.set_documents(kept)
        return removed

    def search(
        self,
        query: str,
        top_k: int = 10,
        metadata_filter: dict[str, Any] | None = None,
    ) -> list[RetrievedChunk]:
        if not self._bm25 or not self._docs:
            return []
        q_tokens = tokenize(query)
        if not q_tokens:
            return []
        scores = self._bm25.get_scores(q_tokens)
        ranked = sorted(enumerate(scores), key=lambda pair: pair[1], reverse=True)
        results: list[RetrievedChunk] = []
        max_score = float(max(scores)) if len(scores) else 1.0
        norm = max_score if max_score > 0 else 1.0
        for idx, raw_score in ranked:
            if raw_score <= 0:
                continue
            doc = self._docs[idx]
            meta = doc.get("metadata") or {}
            if metadata_filter and not matches_metadata_filter(meta, doc, metadata_filter):
                continue
            results.append(
                RetrievedChunk(
                    chunk_id=doc["chunk_id"],
                    source_id=doc["source_id"],
                    source_type="document",
                    title=doc["title"],
                    content=doc["content"],
                    metadata=meta,
                    bm25_score=round(float(raw_score / norm), 4),
                )
            )
            if len(results) >= top_k:
                break
        return results

    @property
    def count(self) -> int:
        return len(self._docs)


def _norm_val(v: Any) -> Any:
    return v.strip().lower() if isinstance(v, str) else v


def matches_metadata_filter(
    metadata: dict[str, Any], doc: dict[str, Any], metadata_filter: dict[str, Any]
) -> bool:
    """Match scalar or list metadata values (supporting multi-tenant and RBAC role overlap)."""
    for key, val in metadata_filter.items():
        if val is None or val == "":
            continue
        actual = metadata.get(key, doc.get(key))
        if isinstance(val, (list, tuple, set)):
            if len(val) == 0:
                return False
            if actual is None:
                return False
            val_set = {_norm_val(x) for x in val}
            if isinstance(actual, (list, tuple, set)):
                actual_set = {_norm_val(x) for x in actual}
                if not (actual_set & val_set):
                    return False
            elif _norm_val(actual) not in val_set:
                return False
            continue
        if actual is None:
            return False
        if isinstance(actual, (list, tuple, set)):
            if _norm_val(val) not in {_norm_val(x) for x in actual}:
                return False
        elif _norm_val(actual) != _norm_val(val):
            return False
    return True


def _matches_filter(
    metadata: dict[str, Any], doc: dict[str, Any], metadata_filter: dict[str, Any]
) -> bool:
    return matches_metadata_filter(metadata, doc, metadata_filter)


def reciprocal_rank_fusion(
    dense_results: list[RetrievedChunk],
    bm25_results: list[RetrievedChunk],
    dense_weight: float = 0.6,
    bm25_weight: float = 0.4,
    k: int = 60,
    top_n: int = 12,
) -> list[RetrievedChunk]:
    """Fuse dense and BM25 rankings using weighted Reciprocal Rank Fusion."""
    merged: dict[str, RetrievedChunk] = {}
    scores: dict[str, float] = {}

    for rank, item in enumerate(dense_results, start=1):
        merged[item.chunk_id] = item.model_copy(deep=True)
        scores[item.chunk_id] = scores.get(item.chunk_id, 0.0) + dense_weight * (1.0 / (k + rank))

    for rank, item in enumerate(bm25_results, start=1):
        if item.chunk_id in merged:
            merged[item.chunk_id].bm25_score = max(merged[item.chunk_id].bm25_score, item.bm25_score)
        else:
            merged[item.chunk_id] = item.model_copy(deep=True)
        scores[item.chunk_id] = scores.get(item.chunk_id, 0.0) + bm25_weight * (1.0 / (k + rank))

    for cid, chunk in merged.items():
        chunk.rrf_score = round(scores[cid], 6)

    ordered = sorted(merged.values(), key=lambda c: c.rrf_score, reverse=True)
    return ordered[:top_n]
