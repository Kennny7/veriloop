"""Tests for Pillar 3: Persistent rule memory and LangGraph System 2 orchestrator."""

from __future__ import annotations

from veriloop.schemas import QueryRequest


def test_rule_memory_persists_and_matches_future_queries(test_services) -> None:
    learned = test_services.memory.learn_from_recovery(
        original_query="latest protein award",
        rewritten_query="2024 Chemistry protein structure prediction David Baker Demis Hassabis",
        failure_reason="missing explicit year range",
        preferred_route="hybrid_plus_sql",
    )
    assert learned["pattern"] == "latest protein award"
    matches = test_services.memory.match_rules("Who got the latest protein award?")
    assert any(r.rule_id == learned["rule_id"] for r in matches)


def test_gateway_blocks_drop_table_query(test_services) -> None:
    resp = test_services.gateway.run(QueryRequest(query="DROP TABLE laureates"))
    assert resp.status == "sql_blocked"
    assert resp.sql_trace is not None
    assert resp.sql_trace.validated is False


def test_gateway_sql_count_query_executes_safely(test_services) -> None:
    resp = test_services.gateway.run(
        QueryRequest(query="How many laureates won the Physics prize grouped by birth country?")
    )
    assert resp.retrieval_plan.route == "hybrid_plus_sql"
    assert resp.sql_trace is not None
    assert resp.sql_trace.validated is True
    assert resp.sql_trace.row_count > 0
    assert len(resp.thinking_trace) >= 4


def test_gateway_applies_seeded_ai_nobel_rule(test_services) -> None:
    resp = test_services.gateway.run(QueryRequest(query="recent AI nobel winner"))
    assert "rule-seed-ai-nobel-2024" in resp.rule_ids_applied
    assert "Hopfield" in resp.retrieval_plan.effective_query or "AlphaFold" in resp.retrieval_plan.effective_query
