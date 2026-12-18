"""Dynamic LLM endpoint profiler that adapts token limits, context slices, and chunking at runtime."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any

import httpx

from veriloop.config import Settings
from veriloop.logging_setup import get_logger

logger = get_logger("veriloop.llm.profiler")

# Baseline defaults used purely for transparent change logging ("old -> new").
BASELINE_CONTEXT_WINDOW = 8192
BASELINE_MAX_TOKENS = 768
BASELINE_CHUNK_SIZE = 1000
BASELINE_CHUNK_OVERLAP = 150
BASELINE_EVIDENCE_CHARS = 900

_MODEL_CONTEXT_HINTS: list[tuple[str, int]] = [
    ("inkling", 655360),
    ("gemma-4", 262144),
    ("qwen3.6", 262144),
    ("gpt-oss", 131072),
    ("gemma-3", 131072),
    ("claude", 200000),
    ("gpt-4.1", 128000),
    ("gpt-4o", 128000),
    ("qwen38", 16384),
    ("qwen3.8", 16384),
    ("qwen2.5", 32768),
    ("qwen3", 32768),
    ("llama-3.3", 131072),
    ("llama-3.2", 131072),
    ("llama-3.1", 131072),
    ("llama3.1", 131072),
    ("llama3", 8192),
    ("mistral", 32768),
    ("deepseek", 65536),
]


@dataclass
class ModelProfile:
    """Computed runtime configuration tuned for a specific LLM endpoint and model."""

    base_url: str
    model: str
    provider_hint: str
    context_window: int
    context_source: str  # "override" | "openai_models_meta" | "ollama_show" | "heuristic"
    requested_token_mode: str  # "auto" | "unlimited" | "fixed"
    effective_token_mode: str  # "unlimited" | "fixed"
    max_output_tokens: int | None  # None = unlimited (omit max_tokens from API request)
    per_chunk_evidence_chars: int
    chunk_size: int
    chunk_overlap: int
    task_max_tokens: dict[str, int | None] = field(default_factory=dict)
    changes_from_baseline: list[str] = field(default_factory=list)
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _infer_context_from_name(model_name: str) -> int:
    ml = model_name.lower()
    for pattern, ctx in _MODEL_CONTEXT_HINTS:
        if pattern in ml:
            return ctx
    return BASELINE_CONTEXT_WINDOW


def probe_model_context(
    base_url: str,
    model: str,
    api_key: str = "",
    timeout: float = 3.5,
) -> tuple[int, str, str]:
    """Probe an OpenAI-compatible or Ollama server to detect its context window and server type.

    Returns (context_window, source_label, provider_hint).
    """
    clean_base = base_url.rstrip("/")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    provider_hint = "openai-compatible"
    model_lower = model.lower()

    # 1. Try OpenAI-compatible GET /models (supports llama.cpp, vLLM, LM Studio, SGLang).
    try:
        with httpx.Client(timeout=timeout) as client:
            resp = client.get(f"{clean_base}/models", headers=headers)
            if resp.status_code == 200:
                payload = resp.json()
                entries = payload.get("data") or payload.get("models") or []
                target = None
                for item in entries:
                    iid = str(item.get("id") or item.get("name") or "").lower()
                    if iid == model_lower or model_lower in iid or iid in model_lower:
                        target = item
                        break
                if target is None and entries:
                    target = entries[0]

                if isinstance(target, dict):
                    owned = str(target.get("owned_by") or "").lower()
                    if owned:
                        provider_hint = owned
                    meta = target.get("meta") if isinstance(target.get("meta"), dict) else {}
                    for candidate in (
                        meta.get("n_ctx"),
                        meta.get("n_ctx_train"),
                        target.get("max_model_len"),
                        target.get("context_length"),
                        target.get("max_context_length"),
                        meta.get("context_length"),
                    ):
                        if candidate is not None:
                            try:
                                ctx_val = int(candidate)
                                if ctx_val >= 512:
                                    return ctx_val, "openai_models_meta", provider_hint
                            except (TypeError, ValueError):
                                pass
    except Exception:
        pass

    # 2. Try Ollama native /api/show if the base URL looks like Ollama (e.g. :11434/v1).
    if ":11434" in clean_base or "ollama" in clean_base.lower():
        provider_hint = "ollama"
        ollama_root = re.sub(r"/v1/?$", "", clean_base)
        try:
            with httpx.Client(timeout=timeout) as client:
                resp = client.post(
                    f"{ollama_root}/api/show",
                    json={"model": model},
                )
                if resp.status_code == 200:
                    data = resp.json()
                    model_info = data.get("model_info") or {}
                    for k, v in model_info.items():
                        if k.endswith("context_length") and isinstance(v, (int, float)) and int(v) >= 512:
                            return int(v), "ollama_show", provider_hint
                    params = str(data.get("parameters") or "")
                    m = re.search(r"num_ctx\s+(\d+)", params)
                    if m and int(m.group(1)) >= 512:
                        return int(m.group(1)), "ollama_show", provider_hint
        except Exception:
            pass

    return _infer_context_from_name(model), "heuristic", provider_hint


def build_model_profile(
    base_url: str,
    model: str,
    settings: Settings,
    api_key: str = "",
    probe_remote: bool = True,
) -> ModelProfile:
    """Compute an optimal, self-adapting ModelProfile and log every adjustment."""
    changes: list[str] = []
    reasons: list[str] = []

    if settings.llm_context_window and settings.llm_context_window >= 512:
        ctx = int(settings.llm_context_window)
        ctx_source = "override"
        provider_hint = "configured"
        reasons.append(f"Using explicit LLM_CONTEXT_WINDOW={ctx}.")
    elif probe_remote:
        ctx, ctx_source, provider_hint = probe_model_context(base_url, model, api_key=api_key)
        reasons.append(f"Detected context_window={ctx} via {ctx_source} on {provider_hint}.")
    else:
        ctx = _infer_context_from_name(model)
        ctx_source = "heuristic"
        provider_hint = "offline-heuristic"
        reasons.append(f"Estimated context_window={ctx} from model name '{model}'.")

    if ctx != BASELINE_CONTEXT_WINDOW:
        changes.append(f"context_window: {BASELINE_CONTEXT_WINDOW} -> {ctx} ({ctx_source})")

    # Adaptive evidence slice & chunking tiers driven by active context window.
    if ctx >= 65536:
        auto_chunk_size = 1500
        auto_chunk_overlap = 200
        evidence_chars = 3200
    elif ctx >= 16384:
        auto_chunk_size = 1100
        auto_chunk_overlap = 160
        evidence_chars = 1800
    else:
        auto_chunk_size = 700
        auto_chunk_overlap = 100
        evidence_chars = 900

    chunk_size = int(settings.chunk_size) if settings.chunk_size > 0 else auto_chunk_size
    chunk_overlap = int(settings.chunk_overlap) if settings.chunk_overlap > 0 else auto_chunk_overlap
    if chunk_overlap >= chunk_size:
        old_ov = chunk_overlap
        chunk_overlap = max(0, chunk_size // 5)
        changes.append(f"chunk_overlap clamped: {old_ov} -> {chunk_overlap} (must be < chunk_size)")

    if chunk_size != BASELINE_CHUNK_SIZE:
        src = "override" if settings.chunk_size > 0 else "auto"
        changes.append(f"chunk_size: {BASELINE_CHUNK_SIZE} -> {chunk_size} ({src})")
    if chunk_overlap != BASELINE_CHUNK_OVERLAP:
        src = "override" if settings.chunk_overlap > 0 else "auto"
        changes.append(f"chunk_overlap: {BASELINE_CHUNK_OVERLAP} -> {chunk_overlap} ({src})")
    if evidence_chars != BASELINE_EVIDENCE_CHARS:
        changes.append(f"per_chunk_evidence_chars: {BASELINE_EVIDENCE_CHARS} -> {evidence_chars}")

    # Token output mode adaptation ("auto" | "unlimited" | "fixed").
    req_mode = (settings.llm_token_mode or "auto").strip().lower()
    if req_mode not in ("auto", "unlimited", "fixed"):
        req_mode = "auto"

    if req_mode == "unlimited":
        eff_mode = "unlimited"
        max_out: int | None = None
        reasons.append("LLM_TOKEN_MODE=unlimited: omitting max_tokens so model uses full capacity.")
    elif req_mode == "fixed":
        eff_mode = "fixed"
        max_out = int(settings.llm_max_tokens) if settings.llm_max_tokens > 0 else BASELINE_MAX_TOKENS
        reasons.append(f"LLM_TOKEN_MODE=fixed: capping output at {max_out} tokens.")
    else:
        # auto mode: choose unlimited on large-context endpoints (>= 32k), bounded safe cap on small ones.
        if ctx >= 32768:
            eff_mode = "unlimited"
            max_out = None
            reasons.append(
                f"Auto mode enabled unlimited output because context_window={ctx} >= 32768."
            )
        else:
            eff_mode = "fixed"
            max_out = int(settings.llm_max_tokens) if settings.llm_max_tokens > 0 else 1024
            reasons.append(
                f"Auto mode set output cap to {max_out} tokens for smaller context_window={ctx}."
            )

    new_tok_label = "unlimited" if max_out is None else str(max_out)
    if new_tok_label != str(BASELINE_MAX_TOKENS):
        changes.append(f"max_output_tokens: {BASELINE_MAX_TOKENS} -> {new_tok_label} (mode={eff_mode})")

    # Per-task budgets: keep structured helper tasks tight on small models, open on unlimited large models.
    if eff_mode == "unlimited":
        task_budgets: dict[str, int | None] = {
            "draft": None,
            "sql": 768,
            "nli": 512,
            "rewrite": 256,
            "default": None,
        }
    else:
        cap = max_out or BASELINE_MAX_TOKENS
        task_budgets = {
            "draft": min(cap, 768),
            "sql": min(cap, 384),
            "nli": min(cap, 384),
            "rewrite": min(cap, 160),
            "default": cap,
        }

    profile = ModelProfile(
        base_url=base_url.rstrip("/"),
        model=model,
        provider_hint=provider_hint,
        context_window=ctx,
        context_source=ctx_source,
        requested_token_mode=req_mode,
        effective_token_mode=eff_mode,
        max_output_tokens=max_out,
        per_chunk_evidence_chars=evidence_chars,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        task_max_tokens=task_budgets,
        changes_from_baseline=changes,
        reason=" ".join(reasons),
    )

    logger.info(
        "llm_profile_adapted",
        base_url=profile.base_url,
        model=profile.model,
        provider=profile.provider_hint,
        context_window=profile.context_window,
        context_source=profile.context_source,
        requested_token_mode=profile.requested_token_mode,
        effective_token_mode=profile.effective_token_mode,
        max_output_tokens=new_tok_label,
        per_chunk_evidence_chars=profile.per_chunk_evidence_chars,
        chunk_size=profile.chunk_size,
        chunk_overlap=profile.chunk_overlap,
        changes=profile.changes_from_baseline,
        reason=profile.reason,
    )
    return profile
