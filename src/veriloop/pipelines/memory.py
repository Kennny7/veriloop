"""Pillar 3: Persistent Rule & Ontology Memory backed by YugabyteDB/SQLite and Redis cache."""

from __future__ import annotations

from typing import Any

from veriloop.logging_setup import get_logger
from veriloop.schemas import RuleRecord
from veriloop.storage.bm25_store import tokenize
from veriloop.storage.cache_store import CacheStore
from veriloop.storage.sql_store import SqlStore

logger = get_logger("veriloop.memory")

_RULES_CACHE_KEY = "veriloop:rules:active:v1"


class RuleMemory:
    """Stores and retrieves learned disambiguation rules and user corrections."""

    def __init__(self, sql_store: SqlStore, cache_store: CacheStore) -> None:
        self.sql_store = sql_store
        self.cache_store = cache_store

    def invalidate_cache(self) -> None:
        self.cache_store.delete(_RULES_CACHE_KEY)

    def get_active_rules(self) -> list[RuleRecord]:
        cached = self.cache_store.get_json(_RULES_CACHE_KEY)
        if isinstance(cached, list):
            try:
                return [RuleRecord.model_validate(item) for item in cached]
            except Exception:
                pass
        rules = self.sql_store.list_rules(active_only=True)
        self.cache_store.set_json(
            _RULES_CACHE_KEY,
            [r.model_dump(mode="json") for r in rules],
            ttl_seconds=120,
        )
        return rules

    def match_rules(self, query: str) -> list[RuleRecord]:
        """Match active rules against query by phrase substring or strong token overlap."""
        ql = query.lower().strip()
        q_tokens = set(tokenize(ql))
        matched: list[RuleRecord] = []
        for rule in self.get_active_rules():
            pat = rule.pattern.lower().strip()
            if not pat:
                continue
            pat_tokens = set(tokenize(pat))
            if pat in ql:
                matched.append(rule)
            elif pat_tokens and len(pat_tokens & q_tokens) >= max(2, len(pat_tokens)):
                matched.append(rule)
        if matched:
            self.sql_store.increment_rule_hits([r.rule_id for r in matched])
            self.invalidate_cache()
        return matched

    def learn_from_recovery(
        self,
        original_query: str,
        rewritten_query: str,
        failure_reason: str,
        preferred_route: str = "",
    ) -> dict[str, Any]:
        """Persist a failed-then-fixed query pattern for future prompt injection."""
        q_tokens = tokenize(original_query)
        pattern = " ".join(q_tokens[:4]) if q_tokens else original_query.strip().lower()[:60]
        noise_tokens = {"original", "rewritten", "query", "hint", "failure", "reason"}
        extra_tokens = [
            t for t in tokenize(rewritten_query) if t not in set(q_tokens) and t not in noise_tokens
        ]
        rewrite_hint = " ".join(extra_tokens[:8]) if extra_tokens else rewritten_query[:80]
        instruction = (
            f"Auto-learned after retry recovery ({failure_reason}). "
            f"Expand queries matching '{pattern}' with terms: {rewrite_hint}."
        )
        record = self.sql_store.create_rule(
            pattern=pattern,
            rule_type="disambiguation",
            instruction=instruction,
            rewrite_hint=rewrite_hint,
            preferred_route=preferred_route if preferred_route in ("hybrid", "sql", "hybrid_plus_sql") else "",
            source="auto_learned",
            active=True,
        )
        self.invalidate_cache()
        logger.info(
            "ontology_rule_learned",
            rule_id=record.rule_id,
            pattern=record.pattern,
            rewrite_hint=record.rewrite_hint,
        )
        return record.model_dump(mode="json")

    def format_rules_for_prompt(self, rules: list[RuleRecord]) -> str:
        if not rules:
            return ""
        lines = [f"- [{r.rule_type}] {r.instruction}" for r in rules]
        return "Learned Disambiguation Rules:\n" + "\n".join(lines)
