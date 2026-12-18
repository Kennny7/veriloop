"""Tests for Pillar 1: Adaptive retrieval routing, hybrid RRF, reranking, and SQL guardrails."""

from __future__ import annotations

from veriloop.pipelines.retrieval import build_retrieval_plan, validate_read_only_sql


def test_short_query_widens_threshold_and_boosts_bm25(test_settings) -> None:
    plan = build_retrieval_plan(
        original_query="quantum tunneling",
        effective_query="quantum tunneling",
        matched_rules=[],
        settings=test_settings,
    )
    assert plan.is_short_query is True
    assert plan.vector_threshold == test_settings.short_query_vector_threshold
    assert plan.top_k == test_settings.short_query_top_k
    assert plan.bm25_weight > test_settings.rrf_bm25_weight
    assert plan.route == "hybrid"


def test_analytical_query_routes_to_hybrid_plus_sql(test_settings) -> None:
    q = "How many laureates won the Physics prize between 2015 and 2025 grouped by birth country?"
    plan = build_retrieval_plan(
        original_query=q,
        effective_query=q,
        matched_rules=[],
        settings=test_settings,
    )
    assert plan.is_short_query is False
    assert plan.route == "hybrid_plus_sql"


def test_sql_guardrail_allows_valid_select_join(test_services) -> None:
    schema_map = test_services.sql_store.get_catalog_schema_map()
    sql = (
        "SELECT l.birth_country, COUNT(*) AS cnt "
        "FROM prize_awards pa JOIN laureates l ON pa.laureate_id = l.id "
        "WHERE pa.category = 'Physics' GROUP BY l.birth_country ORDER BY cnt DESC LIMIT 10"
    )
    ok, reason, tables, _ = validate_read_only_sql(sql, schema_map)
    assert ok is True, reason
    assert "prize_awards" in tables
    assert "laureates" in tables


def test_sql_guardrail_blocks_drop_statement(test_services) -> None:
    schema_map = test_services.sql_store.get_catalog_schema_map()
    ok, reason, _, _ = validate_read_only_sql("DROP TABLE laureates", schema_map)
    assert ok is False
    assert reason is not None


def test_sql_guardrail_blocks_unknown_column(test_services) -> None:
    schema_map = test_services.sql_store.get_catalog_schema_map()
    ok, reason, _, _ = validate_read_only_sql(
        "SELECT full_name, social_security_number FROM laureates", schema_map
    )
    assert ok is False
    assert "social_security_number" in (reason or "")


def test_sql_guardrail_blocks_multi_statement_and_comments(test_services) -> None:
    schema_map = test_services.sql_store.get_catalog_schema_map()
    ok1, _, _, _ = validate_read_only_sql("SELECT id FROM laureates; DELETE FROM laureates", schema_map)
    ok2, _, _, _ = validate_read_only_sql("SELECT id FROM laureates -- hidden", schema_map)
    assert ok1 is False
    assert ok2 is False


def test_hybrid_retrieval_returns_relevant_chunk(test_services) -> None:
    plan = build_retrieval_plan("quantum tunnelling", "quantum tunnelling", [], test_services.settings)
    chunks, stats = test_services.retriever.retrieve_hybrid(plan)
    assert len(chunks) > 0
    assert stats["bm25_hits"] > 0
    assert any("John Clarke" in c.content or "tunnelling" in c.content.lower() for c in chunks)
