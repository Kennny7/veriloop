"""Relational SQL store supporting YugabyteDB/PostgreSQL (production) and SQLite (local/CI)."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    create_engine,
    delete,
    func,
    insert,
    select,
    text,
    update,
)
from sqlalchemy.engine import Engine

from veriloop.auth import hash_password
from veriloop.config import Settings
from veriloop.logging_setup import get_logger
from veriloop.schemas import MetadataTableRecord, RuleRecord, UserProfile

logger = get_logger("veriloop.sql_store")

metadata = MetaData()

laureates_table = Table(
    "laureates",
    metadata,
    Column("id", String(64), primary_key=True),
    Column("full_name", String(255), nullable=False),
    Column("known_name", String(255), nullable=False),
    Column("gender", String(32), nullable=True),
    Column("birth_year", Integer, nullable=True),
    Column("birth_country", String(128), nullable=True),
    Column("birth_city", String(128), nullable=True),
    Column("is_organization", Boolean, nullable=False, default=False),
    Column("wikipedia_url", Text, nullable=True),
    Column("biography_summary", Text, nullable=True),
)

nobel_prizes_table = Table(
    "nobel_prizes",
    metadata,
    Column("prize_id", String(64), primary_key=True),
    Column("award_year", Integer, nullable=False, index=True),
    Column("category", String(64), nullable=False, index=True),
    Column("category_fullname", String(255), nullable=False),
    Column("date_awarded", String(32), nullable=True),
    Column("prize_amount_adjusted", Integer, nullable=True),
)

prize_awards_table = Table(
    "prize_awards",
    metadata,
    Column("id", String(128), primary_key=True),
    Column("prize_id", String(64), nullable=False, index=True),
    Column("laureate_id", String(64), nullable=False, index=True),
    Column("award_year", Integer, nullable=False, index=True),
    Column("category", String(64), nullable=False, index=True),
    Column("portion", String(16), nullable=True),
    Column("motivation", Text, nullable=False),
)

documents_table = Table(
    "documents",
    metadata,
    Column("chunk_id", String(128), primary_key=True),
    Column("source_id", String(128), nullable=False, index=True),
    Column("title", String(512), nullable=False),
    Column("content", Text, nullable=False),
    Column("category", String(128), nullable=True, index=True),
    Column("award_year", Integer, nullable=True, index=True),
    Column("metadata_json", Text, nullable=False, default="{}"),
    Column("created_at", DateTime(timezone=True), nullable=False),
)

metadata_catalog_table = Table(
    "metadata_catalog",
    metadata,
    Column("table_name", String(128), primary_key=True),
    Column("description", Text, nullable=False),
    Column("allowed_columns_json", Text, nullable=False),
    Column("sensitive_columns_json", Text, nullable=False, default="[]"),
    Column("updated_at", DateTime(timezone=True), nullable=False),
)

ontology_rules_table = Table(
    "ontology_rules",
    metadata,
    Column("rule_id", String(64), primary_key=True),
    Column("pattern", String(300), nullable=False),
    Column("rule_type", String(64), nullable=False),
    Column("instruction", Text, nullable=False),
    Column("rewrite_hint", Text, nullable=False, default=""),
    Column("preferred_route", String(64), nullable=False, default=""),
    Column("source", String(64), nullable=False, default="auto_learned"),
    Column("hit_count", Integer, nullable=False, default=0),
    Column("active", Boolean, nullable=False, default=True),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("updated_at", DateTime(timezone=True), nullable=False),
)

users_table = Table(
    "users",
    metadata,
    Column("user_id", String(64), primary_key=True),
    Column("email", String(255), nullable=False, unique=True, index=True),
    Column("full_name", String(160), nullable=False),
    Column("password_hash", String(255), nullable=False),
    Column("role", String(32), nullable=False, default="viewer"),
    Column("created_at", DateTime(timezone=True), nullable=False),
)

audit_logs_table = Table(
    "audit_logs",
    metadata,
    Column("trace_id", String(64), primary_key=True),
    Column("query", Text, nullable=False),
    Column("route", String(64), nullable=False),
    Column("status", String(64), nullable=False),
    Column("grounding_score", Float, nullable=False),
    Column("iterations", Integer, nullable=False),
    Column("latency_ms", Float, nullable=False),
    Column("rule_ids_json", Text, nullable=False, default="[]"),
    Column("created_at", DateTime(timezone=True), nullable=False),
)

DEFAULT_CATALOG: list[dict[str, Any]] = [
    {
        "table_name": "laureates",
        "description": "Nobel Prize laureates (individuals and organizations) with birth metadata and Wikipedia summaries.",
        "allowed_columns": [
            "id",
            "full_name",
            "known_name",
            "gender",
            "birth_year",
            "birth_country",
            "birth_city",
            "is_organization",
            "wikipedia_url",
            "biography_summary",
        ],
        "sensitive_columns": [],
    },
    {
        "table_name": "nobel_prizes",
        "description": "Annual Nobel Prize awards across Physics, Chemistry, Physiology or Medicine, Literature, Peace, and Economic Sciences.",
        "allowed_columns": [
            "prize_id",
            "award_year",
            "category",
            "category_fullname",
            "date_awarded",
            "prize_amount_adjusted",
        ],
        "sensitive_columns": [],
    },
    {
        "table_name": "prize_awards",
        "description": "Join table linking each Nobel Prize to its laureates with share portion and official motivation citation.",
        "allowed_columns": [
            "id",
            "prize_id",
            "laureate_id",
            "award_year",
            "category",
            "portion",
            "motivation",
        ],
        "sensitive_columns": [],
    },
]

DEFAULT_STARTER_RULES: list[dict[str, Any]] = [
    {
        "rule_id": "rule-seed-ai-nobel-2024",
        "pattern": "ai nobel",
        "rule_type": "disambiguation",
        "instruction": "Map AI/artificial intelligence Nobel inquiries to 2024 Physics (artificial neural networks) and 2024 Chemistry (protein structure prediction).",
        "rewrite_hint": "2024 Physics artificial neural networks Hopfield Hinton Chemistry AlphaFold Hassabis Jumper Baker",
        "preferred_route": "hybrid_plus_sql",
        "source": "seed_ontology",
    },
    {
        "rule_id": "rule-seed-economics-naming",
        "pattern": "economics",
        "rule_type": "synonym",
        "instruction": "In the database, Economics category is stored as 'Economic Sciences'.",
        "rewrite_hint": "Economic Sciences",
        "preferred_route": "",
        "source": "seed_ontology",
    },
    {
        "rule_id": "rule-seed-medicine-naming",
        "pattern": "medicine",
        "rule_type": "synonym",
        "instruction": "In the database, Medicine category is stored as 'Physiology or Medicine'.",
        "rewrite_hint": "Physiology or Medicine",
        "preferred_route": "",
        "source": "seed_ontology",
    },
]


class SqlStore:
    """Unified SQL repository backed by YugabyteDB/PostgreSQL or SQLite."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.backend_name = "sqlite"
        self.engine: Engine
        self._init_engine()
        self.bootstrap()

    def _init_engine(self) -> None:
        if not self.settings.is_local_mode:
            try:
                engine = create_engine(
                    self.settings.database_url,
                    pool_pre_ping=True,
                    pool_size=5,
                    max_overflow=10,
                    connect_args={"connect_timeout": 5},
                )
                with engine.connect() as conn:
                    conn.execute(text("SELECT 1"))
                self.engine = engine
                self.backend_name = (
                    "yugabytedb"
                    if "15435" in self.settings.database_url or "5433" in self.settings.database_url
                    else "postgresql"
                )
                logger.info("sql_store_connected", backend=self.backend_name)
                return
            except Exception as exc:
                logger.warning("sql_store_primary_unavailable_fallback_sqlite", error=str(exc))

        self.settings.ensure_local_dirs()
        sqlite_url = f"sqlite:///{self.settings.sqlite_fallback_path}"
        self.engine = create_engine(
            sqlite_url,
            connect_args={"check_same_thread": False},
        )
        self.backend_name = "sqlite"
        logger.info("sql_store_connected", backend="sqlite", path=self.settings.sqlite_fallback_path)

    def bootstrap(self) -> None:
        """Create tables and seed default metadata catalog, ontology rules, and users."""
        metadata.create_all(self.engine)
        now = datetime.now(timezone.utc)

        with self.engine.begin() as conn:
            # Seed metadata catalog
            for item in DEFAULT_CATALOG:
                existing = conn.execute(
                    select(metadata_catalog_table.c.table_name).where(
                        metadata_catalog_table.c.table_name == item["table_name"]
                    )
                ).first()
                if not existing:
                    conn.execute(
                        insert(metadata_catalog_table).values(
                            table_name=item["table_name"],
                            description=item["description"],
                            allowed_columns_json=json.dumps(item["allowed_columns"]),
                            sensitive_columns_json=json.dumps(item["sensitive_columns"]),
                            updated_at=now,
                        )
                    )

            # Seed starter ontology rules
            for r in DEFAULT_STARTER_RULES:
                existing = conn.execute(
                    select(ontology_rules_table.c.rule_id).where(
                        ontology_rules_table.c.rule_id == r["rule_id"]
                    )
                ).first()
                if not existing:
                    conn.execute(
                        insert(ontology_rules_table).values(
                            rule_id=r["rule_id"],
                            pattern=r["pattern"],
                            rule_type=r["rule_type"],
                            instruction=r["instruction"],
                            rewrite_hint=r["rewrite_hint"],
                            preferred_route=r["preferred_route"],
                            source=r["source"],
                            hit_count=0,
                            active=True,
                            created_at=now,
                            updated_at=now,
                        )
                    )

            # Seed default admin and viewer demo accounts
            for email, full_name, password, role in [
                (
                    self.settings.admin_email.lower(),
                    "VeriLoop Administrator",
                    self.settings.admin_password,
                    "admin",
                ),
                (
                    self.settings.viewer_email.lower(),
                    "VeriLoop Demo Viewer",
                    self.settings.viewer_password,
                    "viewer",
                ),
            ]:
                existing_user = conn.execute(
                    select(users_table.c.user_id).where(users_table.c.email == email)
                ).first()
                if not existing_user:
                    conn.execute(
                        insert(users_table).values(
                            user_id=f"usr-{uuid.uuid4().hex[:12]}",
                            email=email,
                            full_name=full_name,
                            password_hash=hash_password(password),
                            role=role,
                            created_at=now,
                        )
                    )

    # ---- Nobel relational data ----

    def replace_nobel_data(
        self,
        laureates: list[dict[str, Any]],
        prizes: list[dict[str, Any]],
        awards: list[dict[str, Any]],
    ) -> None:
        with self.engine.begin() as conn:
            conn.execute(delete(prize_awards_table))
            conn.execute(delete(nobel_prizes_table))
            conn.execute(delete(laureates_table))
            if laureates:
                conn.execute(insert(laureates_table), laureates)
            if prizes:
                conn.execute(insert(nobel_prizes_table), prizes)
            if awards:
                conn.execute(insert(prize_awards_table), awards)

    def upsert_documents(self, docs: list[dict[str, Any]]) -> None:
        now = datetime.now(timezone.utc)
        with self.engine.begin() as conn:
            for d in docs:
                meta = d.get("metadata") or {}
                row = {
                    "chunk_id": d["chunk_id"],
                    "source_id": d.get("source_id", d["chunk_id"]),
                    "title": d.get("title", ""),
                    "content": d.get("content", ""),
                    "category": str(meta.get("category", "")) or None,
                    "award_year": int(meta["award_year"]) if meta.get("award_year") else None,
                    "metadata_json": json.dumps(meta),
                    "created_at": now,
                }
                existing = conn.execute(
                    select(documents_table.c.chunk_id).where(
                        documents_table.c.chunk_id == d["chunk_id"]
                    )
                ).first()
                if existing:
                    conn.execute(
                        update(documents_table)
                        .where(documents_table.c.chunk_id == d["chunk_id"])
                        .values(**{k: v for k, v in row.items() if k != "chunk_id"})
                    )
                else:
                    conn.execute(insert(documents_table).values(**row))

    def list_documents(self) -> list[dict[str, Any]]:
        with self.engine.connect() as conn:
            rows = conn.execute(select(documents_table)).mappings().all()
        docs: list[dict[str, Any]] = []
        for row in rows:
            try:
                meta = json.loads(row["metadata_json"] or "{}")
            except Exception:
                meta = {}
            docs.append(
                {
                    "chunk_id": row["chunk_id"],
                    "source_id": row["source_id"],
                    "title": row["title"],
                    "content": row["content"],
                    "metadata": meta,
                }
            )
        return docs

    def delete_documents_by_source(self, source_id: str, tenant_id: str | None = None) -> int:
        with self.engine.begin() as conn:
            rows = conn.execute(
                select(documents_table.c.chunk_id, documents_table.c.metadata_json).where(
                    documents_table.c.source_id == source_id
                )
            ).fetchall()
            target_ids: list[str] = []
            for cid, meta_raw in rows:
                if tenant_id is None:
                    target_ids.append(str(cid))
                else:
                    try:
                        meta = json.loads(meta_raw or "{}")
                    except Exception:
                        meta = {}
                    if str(meta.get("tenant_id", "")).lower() == tenant_id.lower():
                        target_ids.append(str(cid))
            if not target_ids:
                return 0
            res = conn.execute(
                delete(documents_table).where(documents_table.c.chunk_id.in_(target_ids))
            )
            return int(res.rowcount or len(target_ids))

    def get_table_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        with self.engine.connect() as conn:
            for name, tbl in [
                ("laureates", laureates_table),
                ("nobel_prizes", nobel_prizes_table),
                ("prize_awards", prize_awards_table),
                ("documents", documents_table),
                ("ontology_rules", ontology_rules_table),
                ("audit_logs", audit_logs_table),
            ]:
                counts[name] = int(conn.execute(select(func.count()).select_from(tbl)).scalar() or 0)
        return counts

    # ---- Metadata Catalog ----

    def get_metadata_catalog(self) -> list[MetadataTableRecord]:
        counts = self.get_table_counts()
        with self.engine.connect() as conn:
            rows = conn.execute(select(metadata_catalog_table)).mappings().all()
        records: list[MetadataTableRecord] = []
        for r in rows:
            records.append(
                MetadataTableRecord(
                    table_name=r["table_name"],
                    description=r["description"],
                    allowed_columns=json.loads(r["allowed_columns_json"]),
                    sensitive_columns=json.loads(r["sensitive_columns_json"] or "[]"),
                    row_count=counts.get(r["table_name"], 0),
                )
            )
        return records

    def get_catalog_schema_map(self) -> dict[str, set[str]]:
        catalog = self.get_metadata_catalog()
        return {
            rec.table_name.lower(): {
                c.lower()
                for c in rec.allowed_columns
                if c.lower() not in {s.lower() for s in rec.sensitive_columns}
            }
            for rec in catalog
        }

    def update_metadata_table(
        self,
        table_name: str,
        description: str,
        allowed_columns: list[str],
        sensitive_columns: list[str],
    ) -> MetadataTableRecord | None:
        now = datetime.now(timezone.utc)
        with self.engine.begin() as conn:
            existing = conn.execute(
                select(metadata_catalog_table.c.table_name).where(
                    metadata_catalog_table.c.table_name == table_name
                )
            ).first()
            if not existing:
                return None
            conn.execute(
                update(metadata_catalog_table)
                .where(metadata_catalog_table.c.table_name == table_name)
                .values(
                    description=description,
                    allowed_columns_json=json.dumps(allowed_columns),
                    sensitive_columns_json=json.dumps(sensitive_columns),
                    updated_at=now,
                )
            )
        for rec in self.get_metadata_catalog():
            if rec.table_name == table_name:
                return rec
        return None

    # ---- Read-only SQL Execution ----

    def execute_read_only_sql(self, sql: str, max_rows: int = 50) -> list[dict[str, Any]]:
        clean = sql.strip().rstrip(";")
        if " limit " not in clean.lower():
            clean = f"{clean} LIMIT {max_rows}"
        with self.engine.connect() as conn:
            if self.backend_name in ("postgresql", "yugabytedb"):
                conn.execute(text("SET TRANSACTION READ ONLY"))
            result = conn.execute(text(clean))
            rows = [dict(row._mapping) for row in result.fetchmany(max_rows)]
        return rows

    # ---- Ontology Rules ----

    def list_rules(self, active_only: bool = False) -> list[RuleRecord]:
        stmt = select(ontology_rules_table).order_by(ontology_rules_table.c.updated_at.desc())
        if active_only:
            stmt = stmt.where(ontology_rules_table.c.active.is_(True))
        with self.engine.connect() as conn:
            rows = conn.execute(stmt).mappings().all()
        return [
            RuleRecord(
                rule_id=r["rule_id"],
                pattern=r["pattern"],
                rule_type=r["rule_type"],
                instruction=r["instruction"],
                rewrite_hint=r["rewrite_hint"] or "",
                preferred_route=r["preferred_route"] or "",
                source=r["source"],
                hit_count=int(r["hit_count"]),
                active=bool(r["active"]),
                created_at=r["created_at"],
                updated_at=r["updated_at"],
            )
            for r in rows
        ]

    def create_rule(
        self,
        pattern: str,
        rule_type: str,
        instruction: str,
        rewrite_hint: str = "",
        preferred_route: str = "",
        source: str = "manual",
        active: bool = True,
    ) -> RuleRecord:
        now = datetime.now(timezone.utc)
        norm_pattern = pattern.strip().lower()
        with self.engine.begin() as conn:
            existing = conn.execute(
                select(ontology_rules_table).where(
                    func.lower(ontology_rules_table.c.pattern) == norm_pattern
                )
            ).mappings().first()
            if existing:
                rule_id = existing["rule_id"]
                conn.execute(
                    update(ontology_rules_table)
                    .where(ontology_rules_table.c.rule_id == rule_id)
                    .values(
                        rule_type=rule_type,
                        instruction=instruction,
                        rewrite_hint=rewrite_hint,
                        preferred_route=preferred_route,
                        source=source,
                        active=active,
                        updated_at=now,
                    )
                )
            else:
                rule_id = f"rule-{uuid.uuid4().hex[:10]}"
                conn.execute(
                    insert(ontology_rules_table).values(
                        rule_id=rule_id,
                        pattern=norm_pattern,
                        rule_type=rule_type,
                        instruction=instruction,
                        rewrite_hint=rewrite_hint,
                        preferred_route=preferred_route,
                        source=source,
                        hit_count=0,
                        active=active,
                        created_at=now,
                        updated_at=now,
                    )
                )
        for rec in self.list_rules():
            if rec.rule_id == rule_id:
                return rec
        raise RuntimeError("Failed to retrieve created rule.")

    def increment_rule_hits(self, rule_ids: list[str]) -> None:
        if not rule_ids:
            return
        now = datetime.now(timezone.utc)
        with self.engine.begin() as conn:
            for rid in rule_ids:
                conn.execute(
                    update(ontology_rules_table)
                    .where(ontology_rules_table.c.rule_id == rid)
                    .values(hit_count=ontology_rules_table.c.hit_count + 1, updated_at=now)
                )

    def delete_rule(self, rule_id: str) -> bool:
        with self.engine.begin() as conn:
            res = conn.execute(
                delete(ontology_rules_table).where(ontology_rules_table.c.rule_id == rule_id)
            )
            return res.rowcount > 0

    def toggle_rule(self, rule_id: str, active: bool) -> RuleRecord | None:
        now = datetime.now(timezone.utc)
        with self.engine.begin() as conn:
            res = conn.execute(
                update(ontology_rules_table)
                .where(ontology_rules_table.c.rule_id == rule_id)
                .values(active=active, updated_at=now)
            )
            if res.rowcount == 0:
                return None
        for rec in self.list_rules():
            if rec.rule_id == rule_id:
                return rec
        return None

    # ---- Users / Auth ----

    def get_user_by_email(self, email: str) -> dict[str, Any] | None:
        with self.engine.connect() as conn:
            row = conn.execute(
                select(users_table).where(func.lower(users_table.c.email) == email.lower())
            ).mappings().first()
        return dict(row) if row else None

    def create_user(
        self, email: str, full_name: str, password: str, role: str = "viewer"
    ) -> UserProfile:
        now = datetime.now(timezone.utc)
        uid = f"usr-{uuid.uuid4().hex[:12]}"
        with self.engine.begin() as conn:
            conn.execute(
                insert(users_table).values(
                    user_id=uid,
                    email=email.lower(),
                    full_name=full_name,
                    password_hash=hash_password(password),
                    role=role,
                    created_at=now,
                )
            )
        return UserProfile(
            user_id=uid,
            email=email.lower(),
            full_name=full_name,
            role="admin" if role == "admin" else "viewer",
            created_at=now,
        )

    # ---- Audit Logs ----

    def record_audit_log(
        self,
        trace_id: str,
        query: str,
        route: str,
        status: str,
        grounding_score: float,
        iterations: int,
        latency_ms: float,
        rule_ids: list[str],
    ) -> None:
        now = datetime.now(timezone.utc)
        try:
            with self.engine.begin() as conn:
                conn.execute(
                    insert(audit_logs_table).values(
                        trace_id=trace_id,
                        query=query,
                        route=route,
                        status=status,
                        grounding_score=grounding_score,
                        iterations=iterations,
                        latency_ms=latency_ms,
                        rule_ids_json=json.dumps(rule_ids),
                        created_at=now,
                    )
                )
        except Exception as exc:
            logger.warning("audit_log_write_failed", error=str(exc))

    def list_audit_logs(self, limit: int = 50) -> list[dict[str, Any]]:
        with self.engine.connect() as conn:
            rows = (
                conn.execute(
                    select(audit_logs_table)
                    .order_by(audit_logs_table.c.created_at.desc())
                    .limit(limit)
                )
                .mappings()
                .all()
            )
        return [
            {
                "trace_id": r["trace_id"],
                "query": r["query"],
                "route": r["route"],
                "status": r["status"],
                "grounding_score": r["grounding_score"],
                "iterations": r["iterations"],
                "latency_ms": r["latency_ms"],
                "rule_ids": json.loads(r["rule_ids_json"] or "[]"),
                "created_at": r["created_at"].isoformat() if r["created_at"] else None,
            }
            for r in rows
        ]

    def health(self) -> dict[str, Any]:
        try:
            with self.engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            return {"backend": self.backend_name, "ok": True, "counts": self.get_table_counts()}
        except Exception as exc:
            return {"backend": self.backend_name, "ok": False, "error": str(exc)}
