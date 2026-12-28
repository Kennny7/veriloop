"""Integration tests for FastAPI REST endpoints and JWT/RBAC auth."""

from __future__ import annotations

from fastapi.testclient import TestClient


def test_health_ready_metrics_and_presets(api_client: TestClient) -> None:
    h = api_client.get("/health")
    assert h.status_code == 200
    assert h.json()["version"] == "0.1.0"

    r = api_client.get("/ready")
    assert r.status_code == 200
    assert r.json()["status"] == "ready"

    m = api_client.get("/metrics")
    assert m.status_code == 200
    assert "veriloop_queries_total" in m.text

    p = api_client.get("/demo/presets")
    assert p.status_code == 200
    assert len(p.json()) >= 5


def test_query_and_verify_endpoints(api_client: TestClient) -> None:
    q = api_client.post("/query", json={"query": "quantum tunnelling", "include_trace": True})
    assert q.status_code == 200
    body = q.json()
    assert body["retrieval_plan"]["is_short_query"] is True
    assert len(body["thinking_trace"]) >= 3

    v = api_client.post(
        "/verify",
        json={
            "claim_or_answer": "John Hopfield won the 2024 Nobel Prize in Chemistry for protein folding.",
            "query_context": "John Hopfield 2024 Nobel Prize",
            "strict_mode": True,
        },
    )
    assert v.status_code == 200
    assert v.json()["audit"]["overall_status"] == "rejected"


def test_auth_rbac_protects_admin_endpoints(api_client: TestClient) -> None:
    # Unauthenticated mutation must fail.
    unauth = api_client.post(
        "/rules",
        json={
            "pattern": "quantum test",
            "rule_type": "synonym",
            "instruction": "Test rule requiring admin auth.",
        },
    )
    assert unauth.status_code == 401

    # Viewer token must receive 403 on admin endpoint.
    viewer_login = api_client.post(
        "/auth/login",
        json={"email": "demo@veriloop.local", "password": "VeriLoopDemo!2026"},
    )
    assert viewer_login.status_code == 200
    viewer_headers = {"Authorization": f"Bearer {viewer_login.json()['access_token']}"}
    forbidden = api_client.post(
        "/rules",
        headers=viewer_headers,
        json={
            "pattern": "viewer blocked",
            "rule_type": "synonym",
            "instruction": "Should be forbidden for viewer.",
        },
    )
    assert forbidden.status_code == 403

    # Admin token can create and delete rules.
    admin_login = api_client.post(
        "/auth/login",
        json={"email": "admin@veriloop.local", "password": "VeriLoopAdmin!2026"},
    )
    assert admin_login.status_code == 200
    admin_headers = {"Authorization": f"Bearer {admin_login.json()['access_token']}"}
    created = api_client.post(
        "/rules",
        headers=admin_headers,
        json={
            "pattern": "neural net",
            "rule_type": "synonym",
            "instruction": "Expand neural net queries to artificial neural networks.",
            "rewrite_hint": "artificial neural networks",
        },
    )
    assert created.status_code == 200
    rid = created.json()["rule_id"]
    deleted = api_client.delete(f"/rules/{rid}", headers=admin_headers)
    assert deleted.status_code == 200


def test_cross_service_policy_sync_and_graceful_companions(api_client: TestClient) -> None:
    # 1. Policy endpoint works standalone and applies EvalGrid downstream policy cleanly
    initial_pol = api_client.get("/policy")
    assert initial_pol.status_code == 200
    assert initial_pol.json()["active_thresholds"]["entailment_threshold"] == 0.65

    payload = {
        "source_service": "evalgrid",
        "drift_status": "warning",
        "thresholds": {
            "entailment_threshold": 0.74,
            "contradiction_threshold": 0.45,
            "max_thinking_retries": 3,
            "short_query_vector_threshold": 0.20,
        },
        "failure_patterns": [
            {
                "pattern": "super bowl 50 broncos",
                "rule_type": "correction",
                "instruction": "Verify score and year strictly against DB rows.",
                "rewrite_hint": "Denver Broncos 24-10",
                "source_eval_id": "ev-test-1",
                "observed_score": 0.35,
                "failure_reason": "ungrounded_number:99",
            }
        ],
        "rationale": ["Unit test drift warning"],
    }
    sync1 = api_client.post("/integrations/evalgrid/policy", json=payload)
    assert sync1.status_code == 200
    assert sync1.json()["active_thresholds"]["entailment_threshold"] == 0.74
    assert sync1.json()["installed_rules_count"] == 1

    # Re-sending same pattern deduplicates instead of duplicating rules
    sync2 = api_client.post("/integrations/evalgrid/policy", json=payload)
    assert sync2.status_code == 200
    assert sync2.json()["installed_rules_count"] == 0
    assert "super bowl 50 broncos" in sync2.json()["skipped_duplicate_patterns"]

    # 2. Requesting SchemaPulse / EvalGrid when unreachable degrades gracefully without crashing
    svc = api_client.app.state.services
    svc.settings.schemapulse_base_url = "http://127.0.0.1:1"
    svc.schemapulse.base_url = "http://127.0.0.1:1"
    svc.settings.evalgrid_base_url = "http://127.0.0.1:1"
    svc.evalgrid.base_url = "http://127.0.0.1:1"

    fallback_resp = api_client.post(
        "/query",
        json={
            "query": "quantum tunneling",
            "use_schemapulse": True,
            "emit_telemetry": True,
            "include_trace": True,
        },
    )
    assert fallback_resp.status_code == 200
    fb_body = fallback_resp.json()
    assert fb_body["schemapulse_used"] is False
    assert fb_body["telemetry_emitted"] is False
    assert any(step["stage"] == "schema_pulse_context" for step in fb_body["thinking_trace"])

    # 3. Simulated connected 3-service flow via mocked companion clients
    svc.schemapulse.get_schema_context = lambda question, tenant_id="acme_maritime", top_k=4: {  # type: ignore[method-assign]
        "tenant_id": tenant_id,
        "cache_hit": True,
        "join_paths": ["portal_coastal_request.dest_mst_cd = lrit_ddp_regular_mst.mst_cd"],
        "tables": [
            {
                "table_name": "portal_coastal_request",
                "description": "Coastal vessel clearance requests",
                "required_tenant_filter": f"tenant_id = '{tenant_id}'",
                "relevance_score": 0.95,
                "allowed_columns": [{"name": "req_id", "type": "TEXT", "meaning": "Request ID", "enum_values": []}],
                "blocked_sensitive_columns": ["tax_ref_no"],
            }
        ],
    }
    svc.schemapulse.execute_sandbox_query = lambda sql, tenant_id="acme_maritime", limit=25: {  # type: ignore[method-assign]
        "audit_id": "SBX-UNIT-1",
        "allowed": True,
        "decision": "executed",
        "rewritten_sql": "SELECT COUNT(*) AS request_count FROM portal_coastal_request WHERE tenant_id = 'acme_maritime' LIMIT 25",
        "transformations": ["Injected tenant filter"],
        "columns": ["request_count"],
        "rows": [{"request_count": 7}],
        "row_count": 1,
    }
    svc.evalgrid.emit_telemetry = lambda payload: {"accepted": True, "message_id": "msg-unit-1", "queue_depth": 1}  # type: ignore[method-assign]

    connected = api_client.post(
        "/query",
        json={
            "query": "How many pending coastal clearance requests exist?",
            "tenant_id": "acme_maritime",
            "use_schemapulse": True,
            "emit_telemetry": True,
            "include_trace": True,
        },
    )
    assert connected.status_code == 200
    c_body = connected.json()
    assert c_body["schemapulse_used"] is True
    assert c_body["telemetry_emitted"] is True
    assert c_body["evalgrid_message_id"] == "msg-unit-1"
    assert c_body["sql_trace"]["validated"] is True
    assert c_body["sql_trace"]["row_count"] == 1


def test_multitenant_rbac_ingest_query_and_delete(api_client: TestClient) -> None:
    admin_login = api_client.post(
        "/auth/login",
        json={"email": "admin@veriloop.local", "password": "VeriLoopAdmin!2026"},
    )
    headers = {"Authorization": f"Bearer {admin_login.json()['access_token']}"}

    # Ingest tenant A HR-only document with pre-split page chunks
    ing_a = api_client.post(
        "/ingest",
        headers=headers,
        json={
            "title": "Acme Leave Policy",
            "source_id": "doc-acme-hr-1",
            "metadata": {"tenant_id": "acme", "document_id": "doc-acme-hr-1", "allowed_roles": ["HR"]},
            "chunks": [
                {
                    "content": "Acme employees receive 22 paid vacation days per calendar year.",
                    "page_number": 2,
                    "chunk_index": 0,
                }
            ],
        },
    )
    assert ing_a.status_code == 200
    assert ing_a.json()["chunks_created"] == 1

    # Ingest tenant B document with overlapping terms
    ing_b = api_client.post(
        "/ingest",
        headers=headers,
        json={
            "title": "Globex Leave Policy",
            "source_id": "doc-globex-hr-1",
            "metadata": {"tenant_id": "globex", "document_id": "doc-globex-hr-1", "allowed_roles": ["HR"]},
            "chunks": [
                {
                    "content": "Globex employees receive 99 paid vacation days per year.",
                    "page_number": 1,
                    "chunk_index": 0,
                }
            ],
        },
    )
    assert ing_b.status_code == 200

    # Tenant A + HR role gets Acme doc only (never Globex or Nobel docs)
    q_ok = api_client.post(
        "/query",
        json={
            "query": "paid vacation days",
            "tenant_id": "acme",
            "metadata_filter": {"allowed_roles": ["HR"]},
            "use_schemapulse": False,
            "include_trace": True,
        },
    )
    assert q_ok.status_code == 200
    res_ok = q_ok.json()
    assert len(res_ok["evidence"]) == 1
    assert res_ok["evidence"][0]["source_id"] == "doc-acme-hr-1"
    assert res_ok["evidence"][0]["metadata"]["page_number"] == 2
    assert "Nobel" not in res_ok["final_answer"]

    # Tenant A + GENERAL role cannot see HR-only document
    q_denied = api_client.post(
        "/query",
        json={
            "query": "paid vacation days",
            "tenant_id": "acme",
            "metadata_filter": {"allowed_roles": ["GENERAL"]},
            "use_schemapulse": False,
        },
    )
    assert q_denied.status_code == 200
    assert q_denied.json()["evidence"] == []
    assert q_denied.json()["status"] == "insufficient_records"

    # Delete tenant A document cleanly removes it from all stores
    del_resp = api_client.delete("/ingest/doc-acme-hr-1?tenant_id=acme", headers=headers)
    assert del_resp.status_code == 200
    assert del_resp.json()["sql_deleted"] == 1

    q_after = api_client.post(
        "/query",
        json={
            "query": "paid vacation days",
            "tenant_id": "acme",
            "metadata_filter": {"allowed_roles": ["HR"]},
            "use_schemapulse": False,
        },
    )
    assert q_after.status_code == 200
    assert q_after.json()["evidence"] == []


def test_ready_caches_llm_health_and_probes_in_parallel(
    test_services, api_client: TestClient, monkeypatch
) -> None:
    """/ready must probe candidates concurrently and reuse cached health within TTL."""
    calls: list[str] = []

    test_services.llm_client.candidates = [
        {"key": "primary", "base_url": "http://slow-1.local/v1", "model": "m1", "api_key": ""},
        {"key": "fallback_1", "base_url": "http://slow-2.local/v1", "model": "m2", "api_key": ""},
        {"key": "fallback_2", "base_url": "http://slow-3.local/v1", "model": "m3", "api_key": ""},
    ]
    test_services.llm_client._health_cache = None

    def _fake_probe(cand: dict[str, str], timeout: float) -> tuple[dict[str, str], bool, str]:
        calls.append(cand["key"])
        return cand, cand["key"] == "fallback_1", "" if cand["key"] == "fallback_1" else "down"

    monkeypatch.setattr(test_services.llm_client, "_probe_candidate", _fake_probe)

    r1 = api_client.get("/ready")
    assert r1.status_code == 200
    assert len(calls) == 3
    assert r1.json()["backends"]["llm"]["fallback_ok"] is True

    # Cached response should avoid re-probing remote candidates.
    r2 = api_client.get("/ready")
    assert r2.status_code == 200
    assert len(calls) == 3

    # Explicit refresh bypasses TTL cache cleanly.
    r3 = api_client.get("/ready?refresh=true")
    assert r3.status_code == 200
    assert len(calls) == 6
