"""Real public dataset loader using Nobel Prize API v2.1 and Wikipedia REST summaries."""

from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import httpx

from veriloop.config import Settings
from veriloop.logging_setup import get_logger
from veriloop.storage.bm25_store import BM25Index
from veriloop.storage.object_store import ObjectStore
from veriloop.storage.sql_store import SqlStore
from veriloop.storage.vector_store import VectorStore

logger = get_logger("veriloop.ingestion")

NOBEL_API_URL = "https://api.nobelprize.org/2.1/nobelPrizes"
WIKI_SUMMARY_URL = "https://en.wikipedia.org/api/rest_v1/page/summary/"
USER_AGENT = "VeriLoop/0.1.0 (https://github.com/Kennny7/VeriLoop; educational RAG demo)"


def _safe_int(val: Any) -> int | None:
    try:
        return int(str(val)[:4])
    except Exception:
        return None


def _slug_from_wiki_url(url: str) -> str:
    if not url or "/wiki/" not in url:
        return ""
    return url.split("/wiki/", 1)[1].split("#", 1)[0]


def chunk_text(text: str, chunk_size: int = 1500, chunk_overlap: int = 200) -> list[str]:
    """Split long text into overlapping windows honoring word boundaries where possible."""
    cleaned = text.strip()
    if not cleaned:
        return []
    safe_size = max(120, int(chunk_size))
    safe_overlap = max(0, min(int(chunk_overlap), safe_size - 20))
    if len(cleaned) <= safe_size:
        return [cleaned]
    chunks: list[str] = []
    start = 0
    while start < len(cleaned):
        end = min(len(cleaned), start + safe_size)
        if end < len(cleaned):
            ws = cleaned.rfind(" ", start + safe_size // 2, end)
            if ws > start:
                end = ws
        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(cleaned):
            break
        start = max(start + 1, end - safe_overlap)
    return chunks


def download_nobel_snapshot(
    output_path: Path,
    start_year: int = 2000,
    end_year: int = 2025,
    enrich_wikipedia_recent_from: int = 2018,
    max_wiki_fetches: int = 60,
) -> dict[str, Any]:
    """Fetch real Nobel Prize data (and recent Wikipedia summaries) into a JSON snapshot."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": USER_AGENT}
    prizes_raw: list[dict[str, Any]] = []

    with httpx.Client(timeout=20.0, headers=headers, follow_redirects=True) as client:
        offset = 0
        limit = 50
        while True:
            resp = client.get(
                NOBEL_API_URL,
                params={
                    "nobelPrizeYear": start_year,
                    "yearTo": end_year,
                    "limit": limit,
                    "offset": offset,
                },
            )
            resp.raise_for_status()
            payload = resp.json()
            batch = payload.get("nobelPrizes") or []
            if not batch:
                break
            prizes_raw.extend(batch)
            meta = payload.get("meta") or {}
            total = int(meta.get("count") or len(prizes_raw))
            offset += len(batch)
            if offset >= total or offset >= 500:
                break

        # Fetch laureate details in bulk pages (fast!) instead of hundreds of single calls.
        laureate_details: dict[str, dict[str, Any]] = {}
        needed_ids: set[str] = set()
        wiki_candidates: list[tuple[str, str]] = []
        for prize in prizes_raw:
            award_year = _safe_int(prize.get("awardYear")) or 0
            for l_ref in prize.get("laureates") or []:
                lid = str(l_ref.get("id") or "")
                if lid:
                    needed_ids.add(lid)
                    if award_year >= enrich_wikipedia_recent_from:
                        wiki_candidates.append((lid, ""))

        l_offset = 0
        while l_offset < 1200:
            try:
                lr = client.get(
                    "https://api.nobelprize.org/2.1/laureates",
                    params={"limit": 200, "offset": l_offset},
                )
                lr.raise_for_status()
                l_data = lr.json()
                l_batch = l_data.get("laureates") or []
                if not l_batch:
                    break
                for item in l_batch:
                    item_id = str(item.get("id") or "")
                    if item_id in needed_ids:
                        laureate_details[item_id] = item
                l_offset += len(l_batch)
                if len(laureate_details) >= len(needed_ids):
                    break
            except Exception as exc:
                logger.warning("bulk_laureate_fetch_stopped", offset=l_offset, error=str(exc))
                break

        # Build deduplicated recent Wikipedia slugs to enrich concurrently.
        wiki_targets: list[tuple[str, str]] = []
        seen_lids: set[str] = set()
        for lid, _ in wiki_candidates:
            if lid in seen_lids:
                continue
            seen_lids.add(lid)
            wiki_url = ((laureate_details.get(lid) or {}).get("wikipedia") or {}).get("english") or ""
            slug = _slug_from_wiki_url(wiki_url)
            if slug:
                wiki_targets.append((lid, slug))
            if len(wiki_targets) >= max_wiki_fetches:
                break

        wiki_summaries: dict[str, str] = {}

        def _fetch_wiki(pair: tuple[str, str]) -> tuple[str, str]:
            lid, slug = pair
            try:
                wr = httpx.get(
                    f"{WIKI_SUMMARY_URL}{slug}",
                    headers=headers,
                    timeout=8.0,
                    follow_redirects=True,
                )
                if wr.status_code == 200:
                    return lid, str(wr.json().get("extract") or "").strip()
            except Exception:
                pass
            return lid, ""

        with ThreadPoolExecutor(max_workers=8) as pool:
            futures = [pool.submit(_fetch_wiki, target) for target in wiki_targets]
            for fut in as_completed(futures):
                lid, extract = fut.result()
                if extract:
                    wiki_summaries[lid] = extract

    snapshot = {
        "source": "Nobel Prize API v2.1 + Wikipedia REST API",
        "start_year": start_year,
        "end_year": end_year,
        "prizes": prizes_raw,
        "laureate_details": laureate_details,
        "wiki_summaries": wiki_summaries,
    }
    output_path.write_text(json.dumps(snapshot, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info(
        "nobel_snapshot_downloaded",
        path=str(output_path),
        prizes=len(prizes_raw),
        laureates=len(laureate_details),
        wiki_summaries=len(wiki_summaries),
    )
    return snapshot


def parse_snapshot_to_records(
    snapshot: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Normalize raw API snapshot into SQL rows and RAG document chunks."""
    prizes_rows: list[dict[str, Any]] = []
    laureates_map: dict[str, dict[str, Any]] = {}
    awards_rows: list[dict[str, Any]] = []
    docs: list[dict[str, Any]] = []

    details_map: dict[str, dict[str, Any]] = snapshot.get("laureate_details") or {}
    wiki_map: dict[str, str] = snapshot.get("wiki_summaries") or {}

    for prize in snapshot.get("prizes") or []:
        year = _safe_int(prize.get("awardYear")) or 0
        category = str((prize.get("category") or {}).get("en") or "Unknown")
        category_full = str((prize.get("categoryFullName") or {}).get("en") or category)
        cat_slug = re.sub(r"[^a-z0-9]+", "_", category.lower()).strip("_")
        prize_id = f"{year}_{cat_slug}"

        prizes_rows.append(
            {
                "prize_id": prize_id,
                "award_year": year,
                "category": category,
                "category_fullname": category_full,
                "date_awarded": str(prize.get("dateAwarded") or "") or None,
                "prize_amount_adjusted": prize.get("prizeAmountAdjusted"),
            }
        )

        laureate_names_in_prize: list[str] = []
        motivations_in_prize: list[str] = []

        for l_ref in prize.get("laureates") or []:
            lid = str(l_ref.get("id") or "")
            if not lid:
                continue
            known_name = str(
                (l_ref.get("knownName") or l_ref.get("orgName") or {}).get("en") or f"Laureate {lid}"
            )
            full_name = str(
                (l_ref.get("fullName") or l_ref.get("orgName") or {}).get("en") or known_name
            )
            motivation = str((l_ref.get("motivation") or {}).get("en") or "").strip().strip('"')
            portion = str(l_ref.get("portion") or "1")
            is_org = "orgName" in l_ref and "knownName" not in l_ref

            detail = details_map.get(lid) or {}
            birth = detail.get("birth") or {}
            birth_place = birth.get("place") or {}
            birth_year = _safe_int(birth.get("date"))
            birth_country = str((birth_place.get("country") or {}).get("en") or "") or None
            birth_city = str((birth_place.get("city") or {}).get("en") or "") or None
            gender = str(detail.get("gender") or "") or None
            wiki_url = str((detail.get("wikipedia") or {}).get("english") or "") or None
            wiki_text = wiki_map.get(lid, "")

            if lid not in laureates_map:
                laureates_map[lid] = {
                    "id": lid,
                    "full_name": full_name,
                    "known_name": known_name,
                    "gender": gender,
                    "birth_year": birth_year,
                    "birth_country": birth_country,
                    "birth_city": birth_city,
                    "is_organization": is_org,
                    "wikipedia_url": wiki_url,
                    "biography_summary": wiki_text or None,
                }

            awards_rows.append(
                {
                    "id": f"{prize_id}_{lid}",
                    "prize_id": prize_id,
                    "laureate_id": lid,
                    "award_year": year,
                    "category": category,
                    "portion": portion,
                    "motivation": motivation or "Awarded the Nobel Prize.",
                }
            )

            laureate_names_in_prize.append(known_name)
            if motivation:
                motivations_in_prize.append(f"{known_name}: {motivation}")

            # Individual laureate document chunk (great for citation & NLI claim auditing).
            origin_part = (
                f" Born in {birth_city}, {birth_country}" if birth_city and birth_country
                else (f" Born in {birth_country}" if birth_country else "")
            )
            if birth_year:
                origin_part += f" ({birth_year})." if origin_part else f" Born in {birth_year}."
            elif origin_part:
                origin_part += "."

            chunk_text = (
                f"{known_name} (full name: {full_name}) won the {year} Nobel Prize in {category} "
                f"({category_full}), receiving share {portion}. Official citation motivation: "
                f"{motivation or 'not specified'}.{origin_part}"
            )
            if wiki_text:
                chunk_text += f" Biography summary: {wiki_text[:1200]}"

            docs.append(
                {
                    "chunk_id": f"award_{year}_{cat_slug}_{lid}",
                    "source_id": f"nobel:{prize_id}:{lid}",
                    "title": f"{year} Nobel Prize in {category} — {known_name}",
                    "content": chunk_text,
                    "metadata": {
                        "category": category,
                        "award_year": year,
                        "laureate_id": lid,
                        "laureate_name": known_name,
                        "birth_country": birth_country or "",
                        "wikipedia_url": wiki_url or "",
                    },
                }
            )

        # Prize-level summary chunk for broad year/category queries.
        if laureate_names_in_prize:
            docs.append(
                {
                    "chunk_id": f"prize_{prize_id}",
                    "source_id": f"nobel:{prize_id}",
                    "title": f"{year} Nobel Prize in {category} Summary",
                    "content": (
                        f"The {year} {category_full} ({category}) was awarded to "
                        f"{', '.join(laureate_names_in_prize)}. "
                        f"Citations: {' | '.join(motivations_in_prize)}."
                    ),
                    "metadata": {
                        "category": category,
                        "award_year": year,
                        "record_type": "prize_summary",
                    },
                }
            )

    return list(laureates_map.values()), prizes_rows, awards_rows, docs


def seed_all_stores(
    settings: Settings,
    sql_store: SqlStore,
    vector_store: VectorStore,
    bm25_index: BM25Index,
    object_store: ObjectStore,
    snapshot_path: Path | None = None,
    force_download: bool = False,
) -> dict[str, Any]:
    """Ensure snapshot exists, store in MinIO, populate SQL tables, Milvus, and BM25."""
    path = snapshot_path or (Path(settings.seed_data_dir) / "nobel_snapshot.json")
    if force_download or not path.exists():
        snapshot = download_nobel_snapshot(
            output_path=path,
            start_year=settings.nobel_start_year,
            end_year=settings.nobel_end_year,
        )
    else:
        snapshot = json.loads(path.read_text(encoding="utf-8"))

    raw_bytes = path.read_bytes()
    object_uri = object_store.put_bytes(
        "snapshots/nobel_snapshot.json",
        raw_bytes,
        content_type="application/json",
    )

    laureates, prizes, awards, docs = parse_snapshot_to_records(snapshot)
    sql_store.replace_nobel_data(laureates=laureates, prizes=prizes, awards=awards)
    sql_store.upsert_documents(docs)
    bm25_index.set_documents(sql_store.list_documents())
    vector_count = vector_store.upsert_documents(docs)

    summary = {
        "snapshot_path": str(path),
        "object_uri": object_uri,
        "laureates_loaded": len(laureates),
        "prizes_loaded": len(prizes),
        "awards_loaded": len(awards),
        "documents_indexed": vector_count,
        "bm25_count": bm25_index.count,
        "vector_backend": vector_store.backend_name,
        "sql_backend": sql_store.backend_name,
        "object_backend": object_store.backend_name,
    }
    logger.info("seed_complete", **summary)
    return summary
