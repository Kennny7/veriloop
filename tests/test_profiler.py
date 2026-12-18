"""Tests for dynamic LLM endpoint profiling, unlimited token mode, and adaptive chunking."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from veriloop.config import Settings
from veriloop.ingestion.nobel_loader import chunk_text
from veriloop.llm.client import OpenAICompatibleLLMClient
from veriloop.llm.profiler import build_model_profile, probe_model_context


def _make_settings(**overrides) -> Settings:
    base = {
        "_env_file": None,
        "veriloop_env": "test",
        "veriloop_backend_mode": "local",
        "llm_token_mode": "auto",
        "llm_max_tokens": 0,
        "llm_context_window": 0,
        "chunk_size": 0,
        "chunk_overlap": 0,
    }
    base.update(overrides)
    return Settings(**base)


def test_probe_detects_llamacpp_n_ctx() -> None:
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "data": [
            {
                "id": "google/gemma-4-26B-A4B-it-qat-q4_0-gguf",
                "owned_by": "llamacpp",
                "meta": {"n_ctx": 262144},
            }
        ]
    }
    mock_client = MagicMock()
    mock_client.__enter__.return_value.get.return_value = mock_resp

    with patch("veriloop.llm.profiler.httpx.Client", return_value=mock_client):
        ctx, src, hint = probe_model_context(
            "http://10.210.8.154:8080/v1",
            "google/gemma-4-26B-A4B-it-qat-q4_0-gguf",
        )

    assert ctx == 262144
    assert src == "openai_models_meta"
    assert hint == "llamacpp"


def test_auto_mode_enables_unlimited_and_1500_200_for_large_context() -> None:
    settings = _make_settings(llm_token_mode="auto")
    with patch(
        "veriloop.llm.profiler.probe_model_context",
        return_value=(262144, "openai_models_meta", "llamacpp"),
    ):
        prof = build_model_profile("http://10.210.8.154:8080/v1", "gemma-4", settings)

    assert prof.effective_token_mode == "unlimited"
    assert prof.max_output_tokens is None
    assert prof.chunk_size == 1500
    assert prof.chunk_overlap == 200
    assert prof.per_chunk_evidence_chars == 3200
    assert any("max_output_tokens" in c for c in prof.changes_from_baseline)
    assert any("chunk_size" in c for c in prof.changes_from_baseline)


def test_auto_mode_bounds_small_context_models() -> None:
    settings = _make_settings(llm_token_mode="auto")
    with patch(
        "veriloop.llm.profiler.probe_model_context",
        return_value=(8192, "heuristic", "ollama"),
    ):
        prof = build_model_profile("http://127.0.0.1:11434/v1", "llama3:8b", settings)

    assert prof.effective_token_mode == "fixed"
    assert prof.max_output_tokens == 1024
    assert prof.chunk_size == 700
    assert prof.chunk_overlap == 100
    assert prof.per_chunk_evidence_chars == 900


def test_unlimited_mode_omits_max_tokens_in_payload() -> None:
    settings = _make_settings(
        llm_base_url="http://mock-llm/v1",
        llm_model="custom-model",
        llm_token_mode="unlimited",
        chunk_size=1500,
        chunk_overlap=200,
    )
    client = OpenAICompatibleLLMClient(settings)
    captured: dict = {}

    def fake_post(url, headers=None, json=None):
        captured["json"] = json
        resp = MagicMock()
        resp.raise_for_status.return_value = None
        resp.json.return_value = {
            "model": "custom-model",
            "choices": [{"message": {"content": "ok"}}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 2},
        }
        return resp

    mock_http = MagicMock()
    mock_http.__enter__.return_value.post.side_effect = fake_post

    with (
        patch(
            "veriloop.llm.profiler.probe_model_context",
            return_value=(8192, "heuristic", "openai-compatible"),
        ),
        patch("veriloop.llm.client.httpx.Client", return_value=mock_http),
    ):
        res = client.chat("sys", "usr", task="draft")

    assert res is not None
    assert "max_tokens" not in captured["json"]
    assert client.active_chunk_config == (1500, 200)


def test_chunk_text_respects_size_and_overlap() -> None:
    text = ("quantum physics nobel discovery " * 80).strip()
    pieces = chunk_text(text, chunk_size=300, chunk_overlap=50)
    assert len(pieces) > 5
    assert all(len(p) <= 300 for p in pieces)


def test_ordered_multi_endpoint_failover_and_key_isolation() -> None:
    settings = _make_settings(
        llm_base_url="http://primary.local:8000/v1",
        llm_model="qwen38",
        llm_api_key="vl-primary-secret",
        llm_fallback_endpoints=(
            "http://fb1.local:8080/v1|google/gemma-4-26B-A4B-it-qat-q4_0-gguf,"
            "http://fb2.local:8080/v1|HauhauCS/Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive:IQ3_M"
        ),
        llm_fallback_base_url="http://127.0.0.1:11434/v1",
        llm_fallback_model="qwen2.5:7b",
    )
    client = OpenAICompatibleLLMClient(settings)
    assert len(client.candidates) == 4
    calls: list[tuple[str, str]] = []

    def fake_post(url, headers=None, json=None):
        calls.append((url, (headers or {}).get("Authorization", "")))
        if "primary.local" in url:
            raise RuntimeError("primary down")
        if "fb1.local" in url:
            resp = MagicMock()
            resp.raise_for_status.return_value = None
            resp.json.return_value = {"choices": [{"message": {"content": ""}}], "usage": {}}
            return resp
        resp = MagicMock()
        resp.raise_for_status.return_value = None
        resp.json.return_value = {
            "model": "qwen3.6",
            "choices": [{"message": {"content": "verified answer"}}],
            "usage": {"prompt_tokens": 4, "completion_tokens": 2},
        }
        return resp

    mock_http = MagicMock()
    mock_http.__enter__.return_value.post.side_effect = fake_post

    with (
        patch(
            "veriloop.llm.profiler.probe_model_context",
            return_value=(16384, "openai_models_meta", "vllm"),
        ),
        patch("veriloop.llm.client.httpx.Client", return_value=mock_http),
    ):
        res = client.chat("sys", "usr", task="draft")

    assert res is not None
    assert res.text == "verified answer"
    assert res.used_fallback is True
    assert calls[0][1] == "Bearer vl-primary-secret"
    assert calls[1][1] == ""
    assert calls[2][1] == ""


def test_context_hints_for_new_models() -> None:
    from veriloop.llm.profiler import _infer_context_from_name

    assert _infer_context_from_name("unsloth/Inkling-2-Mini-GGUF:UD-Q8_K_XL") == 655360
    assert _infer_context_from_name("HauhauCS/Qwen3.6-35B-A3B") == 262144
    assert _infer_context_from_name("qwen38") == 16384
    assert _infer_context_from_name("HauhauCS/GPT-OSS-20B") == 131072
