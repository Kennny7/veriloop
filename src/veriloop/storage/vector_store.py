"""Milvus vector database backend with in-memory cosine fallback for local/CI mode."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from veriloop.config import Settings
from veriloop.logging_setup import get_logger
from veriloop.schemas import RetrievedChunk
from veriloop.storage.bm25_store import matches_metadata_filter
from veriloop.storage.embeddings import EmbeddingClient

logger = get_logger("veriloop.vector_store")


class VectorStore:
    """Stores dense embeddings in Milvus (production) or NumPy memory (local/CI)."""

    def __init__(self, settings: Settings, embeddings: EmbeddingClient) -> None:
        self.settings = settings
        self.embeddings = embeddings
        self.collection_name = settings.milvus_collection
        self.backend_name = "local-cosine"
        self._milvus: Any = None
        self._milvus_alias = f"veriloop_{id(self)}"
        self._local_records: dict[str, dict[str, Any]] = {}
        self._local_vectors: dict[str, np.ndarray] = {}
        self._cache_path = Path(settings.local_object_dir) / f"{self.collection_name}_vectors.npz"

        if settings.should_init_milvus:
            self._init_milvus()
        if self._milvus is None:
            self._load_local_cache()

    def _load_local_cache(self) -> None:
        if not self._cache_path.exists():
            return
        try:
            data = np.load(self._cache_path, allow_pickle=False)
            ids = [str(x) for x in data["ids"].tolist()]
            matrix = data["vectors"]
            records_raw = json.loads(str(data["records_json"].item()))
            if matrix.shape[1] != self.settings.embedding_dim:
                return
            for cid, vec in zip(ids, matrix, strict=False):
                if cid in records_raw:
                    self._local_records[cid] = records_raw[cid]
                    self._local_vectors[cid] = np.asarray(vec, dtype=np.float32)
            logger.info("local_vector_cache_loaded", count=len(self._local_vectors))
        except Exception as exc:
            logger.warning("local_vector_cache_load_failed", error=str(exc))

    def _save_local_cache(self) -> None:
        if not self._local_vectors:
            if self._cache_path.exists():
                self._cache_path.unlink(missing_ok=True)
            return
        try:
            self._cache_path.parent.mkdir(parents=True, exist_ok=True)
            ids = list(self._local_vectors.keys())
            matrix = np.vstack([self._local_vectors[cid] for cid in ids]).astype(np.float32)
            np.savez(
                self._cache_path,
                ids=np.asarray(ids),
                vectors=matrix,
                records_json=np.asarray(json.dumps(self._local_records)),
            )
        except Exception as exc:
            logger.warning("local_vector_cache_save_failed", error=str(exc))

    def _init_milvus(self) -> None:
        try:
            from pymilvus import (
                Collection,
                CollectionSchema,
                DataType,
                FieldSchema,
                connections,
                utility,
            )

            connections.connect(
                alias=self._milvus_alias,
                host=self.settings.milvus_host,
                port=str(self.settings.milvus_port),
                timeout=6,
            )
            if not utility.has_collection(self.collection_name, using=self._milvus_alias):
                fields = [
                    FieldSchema(
                        name="chunk_id",
                        dtype=DataType.VARCHAR,
                        is_primary=True,
                        max_length=128,
                    ),
                    FieldSchema(name="source_id", dtype=DataType.VARCHAR, max_length=128),
                    FieldSchema(name="title", dtype=DataType.VARCHAR, max_length=512),
                    FieldSchema(name="content", dtype=DataType.VARCHAR, max_length=8192),
                    FieldSchema(name="category", dtype=DataType.VARCHAR, max_length=128),
                    FieldSchema(name="award_year", dtype=DataType.INT64),
                    FieldSchema(name="metadata_json", dtype=DataType.VARCHAR, max_length=4096),
                    FieldSchema(
                        name="embedding",
                        dtype=DataType.FLOAT_VECTOR,
                        dim=self.settings.embedding_dim,
                    ),
                ]
                schema = CollectionSchema(
                    fields=fields,
                    description="VeriLoop grounded knowledge chunks",
                )
                coll = Collection(name=self.collection_name, schema=schema, using=self._milvus_alias)
                coll.create_index(
                    field_name="embedding",
                    index_params={
                        "metric_type": "COSINE",
                        "index_type": "HNSW",
                        "params": {"M": 16, "efConstruction": 200},
                    },
                )
            else:
                coll = Collection(name=self.collection_name, using=self._milvus_alias)
            coll.load()
            self._milvus = coll
            self.backend_name = "milvus"
            logger.info(
                "milvus_connected",
                host=self.settings.milvus_host,
                port=self.settings.milvus_port,
                collection=self.collection_name,
            )
        except Exception as exc:
            logger.warning("milvus_unavailable_fallback_local", error=str(exc))
            self._milvus = None
            self.backend_name = "local-cosine"

    def upsert_documents(self, docs: list[dict[str, Any]]) -> int:
        if not docs:
            return 0
        texts = [f"{d.get('title', '')}. {d.get('content', '')}" for d in docs]
        vectors = self.embeddings.embed_texts(texts)

        if self._milvus is not None:
            try:
                ids = [str(d["chunk_id"])[:128] for d in docs]
                expr = f"chunk_id in {json.dumps(ids)}"
                try:
                    self._milvus.delete(expr)
                except Exception:
                    pass
                entities = [
                    ids,
                    [str(d.get("source_id", ""))[:128] for d in docs],
                    [str(d.get("title", ""))[:500] for d in docs],
                    [str(d.get("content", ""))[:8000] for d in docs],
                    [str((d.get("metadata") or {}).get("category", ""))[:120] for d in docs],
                    [int((d.get("metadata") or {}).get("award_year") or 0) for d in docs],
                    [json.dumps(d.get("metadata") or {})[:4000] for d in docs],
                    vectors,
                ]
                self._milvus.insert(entities)
                self._milvus.flush()
                return len(docs)
            except Exception as exc:
                logger.warning("milvus_upsert_failed_fallback_local", error=str(exc))

        for doc, vec in zip(docs, vectors, strict=False):
            cid = str(doc["chunk_id"])
            arr = np.asarray(vec, dtype=np.float32)
            norm = float(np.linalg.norm(arr))
            if norm > 0:
                arr /= norm
            self._local_records[cid] = dict(doc)
            self._local_vectors[cid] = arr
        self._save_local_cache()
        return len(docs)

    def delete_by_source(self, source_id: str, tenant_id: str | None = None) -> int:
        if self._milvus is not None:
            try:
                safe_sid = source_id.replace('"', "")
                self._milvus.delete(f'source_id == "{safe_sid}"')
                self._milvus.flush()
            except Exception as exc:
                logger.warning("milvus_delete_failed", source_id=source_id, error=str(exc))

        to_remove: list[str] = []
        for cid, doc in self._local_records.items():
            meta = doc.get("metadata") or {}
            same_source = str(doc.get("source_id", "")) == source_id
            same_tenant = tenant_id is None or str(meta.get("tenant_id", "")).lower() == tenant_id.lower()
            if same_source and same_tenant:
                to_remove.append(cid)
        for cid in to_remove:
            self._local_records.pop(cid, None)
            self._local_vectors.pop(cid, None)
        if to_remove:
            self._save_local_cache()
        return len(to_remove)

    def search(
        self,
        query: str,
        top_k: int = 10,
        score_threshold: float = 0.25,
        metadata_filter: dict[str, Any] | None = None,
    ) -> list[RetrievedChunk]:
        q_vec = self.embeddings.embed_query(query)

        if self._milvus is not None:
            try:
                expr = _build_milvus_expr(metadata_filter)
                has_extra_filter = bool(
                    metadata_filter
                    and any(k not in ("category", "award_year") and v not in (None, "") for k, v in metadata_filter.items())
                )
                fetch_limit = max(top_k * 6, 60) if has_extra_filter else top_k
                results = self._milvus.search(
                    data=[q_vec],
                    anns_field="embedding",
                    param={"metric_type": "COSINE", "params": {"ef": max(64, fetch_limit * 2)}},
                    limit=fetch_limit,
                    expr=expr or None,
                    output_fields=[
                        "chunk_id",
                        "source_id",
                        "title",
                        "content",
                        "metadata_json",
                    ],
                )
                chunks: list[RetrievedChunk] = []
                for hit in results[0]:
                    score = float(hit.score)
                    if score < score_threshold:
                        continue
                    ent = hit.entity
                    meta_raw = ent.get("metadata_json") or "{}"
                    try:
                        meta = json.loads(meta_raw)
                    except Exception:
                        meta = {}
                    doc_stub = {
                        "chunk_id": str(ent.get("chunk_id")),
                        "source_id": str(ent.get("source_id")),
                    }
                    if metadata_filter and not matches_metadata_filter(meta, doc_stub, metadata_filter):
                        continue
                    chunks.append(
                        RetrievedChunk(
                            chunk_id=str(ent.get("chunk_id")),
                            source_id=str(ent.get("source_id")),
                            source_type="document",
                            title=str(ent.get("title")),
                            content=str(ent.get("content")),
                            metadata=meta,
                            dense_score=round(score, 4),
                        )
                    )
                    if len(chunks) >= top_k:
                        break
                return chunks
            except Exception as exc:
                logger.warning("milvus_search_failed", error=str(exc))

        if not self._local_vectors:
            return []
        q_arr = np.asarray(q_vec, dtype=np.float32)
        q_norm = float(np.linalg.norm(q_arr))
        if q_norm > 0:
            q_arr /= q_norm

        scored: list[tuple[float, dict[str, Any]]] = []
        for cid, vec in self._local_vectors.items():
            doc = self._local_records[cid]
            if metadata_filter and not matches_metadata_filter(doc.get("metadata") or {}, doc, metadata_filter):
                continue
            sim = float(np.dot(q_arr, vec))
            if sim >= score_threshold:
                scored.append((sim, doc))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [
            RetrievedChunk(
                chunk_id=str(doc["chunk_id"]),
                source_id=str(doc.get("source_id", doc["chunk_id"])),
                source_type="document",
                title=str(doc.get("title", "")),
                content=str(doc.get("content", "")),
                metadata=doc.get("metadata") or {},
                dense_score=round(sim, 4),
            )
            for sim, doc in scored[:top_k]
        ]

    @property
    def count(self) -> int:
        if self._milvus is not None:
            try:
                return int(self._milvus.num_entities)
            except Exception:
                return 0
        return len(self._local_records)

    def health(self) -> dict[str, Any]:
        return {
            "backend": self.backend_name,
            "collection": self.collection_name,
            "entities": self.count,
            "embedding_backend": self.embeddings.active_backend,
            "ok": True,
        }


def _build_milvus_expr(metadata_filter: dict[str, Any] | None) -> str:
    if not metadata_filter:
        return ""
    clauses: list[str] = []
    category = metadata_filter.get("category")
    if category:
        safe = str(category).replace('"', "")
        clauses.append(f'category == "{safe}"')
    year = metadata_filter.get("award_year")
    if year not in (None, ""):
        clauses.append(f"award_year == {int(year)}")
    return " and ".join(clauses)


def _local_filter_match(meta: dict[str, Any], metadata_filter: dict[str, Any]) -> bool:
    return matches_metadata_filter(meta, {}, metadata_filter)
