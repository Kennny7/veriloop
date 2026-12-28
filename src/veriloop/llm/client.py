"""OpenAI-compatible LLM client supporting vLLM, llama.cpp, Ollama, and OpenAI."""

from __future__ import annotations

import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import httpx

from veriloop.config import Settings
from veriloop.llm.profiler import ModelProfile, build_model_profile
from veriloop.logging_setup import get_logger

logger = get_logger("veriloop.llm")


class LLMResponse:
    """Structured result from a chat completion request."""

    def __init__(
        self,
        text: str,
        model: str,
        latency_ms: float,
        used_fallback: bool = False,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
    ) -> None:
        self.text = text
        self.model = model
        self.latency_ms = latency_ms
        self.used_fallback = used_fallback
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens


class OpenAICompatibleLLMClient:
    """Calls OpenAI-compatible /chat/completions endpoints with ordered failover chain."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.primary_base = settings.llm_base_url.rstrip("/")
        self.primary_model = settings.llm_model
        self.api_key = settings.llm_api_key
        self.fallback_base = settings.llm_fallback_base_url.rstrip("/")
        self.fallback_model = settings.llm_fallback_model
        self.candidates: list[dict[str, str]] = [
            {
                "key": "primary",
                "base_url": self.primary_base,
                "model": self.primary_model,
                "api_key": self.api_key,
            }
        ]
        for idx, (fb_url, fb_model) in enumerate(settings.llm_fallback_chain, start=1):
            self.candidates.append(
                {
                    "key": f"fallback_{idx}",
                    "base_url": fb_url.rstrip("/"),
                    "model": fb_model,
                    "api_key": "",
                }
            )
        self._down_until: dict[str, float] = {}
        self._profiles: dict[str, ModelProfile] = {}
        self._active_key: str = "primary"
        self._health_lock = threading.Lock()
        self._health_cache: dict[str, Any] | None = None
        self._health_checked_at: float = 0.0

    def _candidate_by_key(self, key: str) -> dict[str, str]:
        for cand in self.candidates:
            if cand["key"] == key:
                return cand
        return self.candidates[0]

    def _get_or_build_profile(self, key: str, probe_remote: bool = True) -> ModelProfile:
        if key in self._profiles:
            return self._profiles[key]
        cand = self._candidate_by_key(key)
        profile = build_model_profile(
            cand["base_url"],
            cand["model"],
            self.settings,
            api_key=cand["api_key"],
            probe_remote=probe_remote,
        )
        self._profiles[key] = profile
        return profile

    def get_active_profile(self, probe_remote: bool = True) -> ModelProfile:
        """Return the currently active endpoint's adapted ModelProfile."""
        return self._get_or_build_profile(self._active_key, probe_remote=probe_remote)

    def _set_active_profile(self, key: str, reason: str) -> ModelProfile:
        prev_key = self._active_key
        prev_prof = self._profiles.get(prev_key)
        new_prof = self._get_or_build_profile(key, probe_remote=True)
        self._active_key = key
        if prev_key != key:
            logger.info(
                "llm_profile_switched",
                reason=reason,
                from_model=prev_prof.model if prev_prof else None,
                from_context_window=prev_prof.context_window if prev_prof else None,
                from_token_mode=prev_prof.effective_token_mode if prev_prof else None,
                to_model=new_prof.model,
                to_context_window=new_prof.context_window,
                to_token_mode=new_prof.effective_token_mode,
                to_evidence_chars=new_prof.per_chunk_evidence_chars,
                to_chunk_size=new_prof.chunk_size,
                to_chunk_overlap=new_prof.chunk_overlap,
            )
        return new_prof

    @property
    def evidence_char_budget(self) -> int:
        """Dynamic per-chunk character slice matched to the active model context window."""
        return self.get_active_profile(probe_remote=False).per_chunk_evidence_chars

    @property
    def active_chunk_config(self) -> tuple[int, int]:
        """Dynamic (chunk_size, chunk_overlap) matched to the active model context window."""
        p = self.get_active_profile(probe_remote=True)
        return p.chunk_size, p.chunk_overlap

    def _resolve_task_max_tokens(
        self,
        profile: ModelProfile,
        task: str,
        explicit_max_tokens: int | None,
    ) -> int | None:
        if explicit_max_tokens is not None and explicit_max_tokens > 0:
            return explicit_max_tokens
        if profile.requested_token_mode == "unlimited":
            return None
        return profile.task_max_tokens.get(task, profile.max_output_tokens)

    def _headers(self, api_key: str | None = None) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        effective_key = self.api_key if api_key is None else api_key
        if effective_key:
            headers["Authorization"] = f"Bearer {effective_key}"
        return headers

    def _call_endpoint(
        self,
        base_url: str,
        model: str,
        messages: list[dict[str, str]],
        profile: ModelProfile,
        task: str = "default",
        max_tokens: int | None = None,
        temperature: float | None = None,
        timeout: float | None = None,
        api_key: str | None = None,
    ) -> LLMResponse:
        start = time.perf_counter()
        resolved_max = self._resolve_task_max_tokens(profile, task, max_tokens)
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": (
                self.settings.llm_temperature if temperature is None else temperature
            ),
        }
        effort = (self.settings.llm_reasoning_effort or "").strip()
        if effort:
            payload["reasoning_effort"] = effort
        # Omitting max_tokens lets vLLM / llama.cpp / OpenAI generate with full unlimited capacity.
        if resolved_max is not None:
            payload["max_tokens"] = resolved_max
        logger.debug(
            "llm_request_budget_applied",
            task=task,
            model=model,
            token_mode=profile.effective_token_mode,
            max_tokens="unlimited" if resolved_max is None else resolved_max,
            context_window=profile.context_window,
        )
        url = f"{base_url}/chat/completions"
        with httpx.Client(timeout=timeout or self.settings.llm_timeout) as client:
            resp = client.post(url, headers=self._headers(api_key=api_key), json=payload)
            resp.raise_for_status()
            data = resp.json()

        choices = data.get("choices") or []
        content = ""
        if choices:
            message = choices[0].get("message") or {}
            content = str(message.get("content") or "").strip()
        usage = data.get("usage") or {}
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return LLMResponse(
            text=content,
            model=str(data.get("model") or model),
            latency_ms=round(elapsed_ms, 2),
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
        )

    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int | None = None,
        temperature: float | None = None,
        task: str = "default",
    ) -> LLMResponse | None:
        """Send a single-turn chat request walking the ordered endpoint failover chain."""
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        now = time.monotonic()
        has_fallbacks = len(self.candidates) > 1
        last_empty: LLMResponse | None = None

        for idx, cand in enumerate(self.candidates):
            key = cand["key"]
            base_url = cand["base_url"]
            model = cand["model"]
            if not base_url:
                continue
            if has_fallbacks and now < self._down_until.get(key, 0.0):
                continue

            is_last = idx == len(self.candidates) - 1
            call_timeout = (
                min(self.settings.llm_timeout, 25.0)
                if not is_last
                else self.settings.llm_timeout
            )
            profile = self._get_or_build_profile(key, probe_remote=True)
            try:
                res = self._call_endpoint(
                    base_url,
                    model,
                    messages,
                    profile=profile,
                    task=task,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    timeout=call_timeout,
                    api_key=cand["api_key"],
                )
                if not res.text and not is_last:
                    last_empty = res
                    self._down_until[key] = time.monotonic() + 60.0
                    logger.warning(
                        "llm_empty_response",
                        endpoint_key=key,
                        base_url=base_url,
                        model=model,
                        task=task,
                    )
                    continue
                self._down_until.pop(key, None)
                reason = "primary_endpoint_healthy" if key == "primary" else "fallback_endpoint_used"
                self._set_active_profile(key, reason=reason)
                res.used_fallback = key != "primary"
                resolved_cap = self._resolve_task_max_tokens(profile, task, max_tokens)
                logger.info(
                    "llm_completion_ok",
                    model=res.model,
                    endpoint_key=key,
                    task=task,
                    token_mode=profile.effective_token_mode,
                    max_tokens="unlimited" if resolved_cap is None else resolved_cap,
                    latency_ms=res.latency_ms,
                    prompt_tokens=res.prompt_tokens,
                    completion_tokens=res.completion_tokens,
                    fallback=res.used_fallback,
                )
                return res
            except Exception as exc:
                self._down_until[key] = time.monotonic() + 60.0
                event_name = "llm_primary_failed" if key == "primary" else "llm_fallback_failed"
                logger.warning(
                    event_name,
                    endpoint_key=key,
                    base_url=base_url,
                    model=model,
                    error=str(exc),
                )
        return last_empty

    def _probe_candidate(self, cand: dict[str, str], timeout: float = 1.2) -> tuple[dict[str, str], bool, str]:
        base_url = cand["base_url"]
        if not base_url:
            return cand, False, "empty URL"
        try:
            with httpx.Client(timeout=timeout) as client:
                r = client.get(
                    f"{base_url}/models",
                    headers=self._headers(api_key=cand["api_key"]),
                )
                ok = r.status_code == 200
                return cand, ok, "" if ok else f"HTTP {r.status_code}"
        except Exception as exc:
            return cand, False, str(exc)

    def check_health(
        self,
        max_age_seconds: float = 30.0,
        timeout: float = 1.2,
    ) -> dict[str, Any]:
        """Probe primary and all ordered fallback /models endpoints concurrently with short TTL cache."""
        now = time.monotonic()
        with self._health_lock:
            if (
                max_age_seconds > 0
                and self._health_cache is not None
                and (now - self._health_checked_at) < max_age_seconds
            ):
                return dict(self._health_cache)

        cands = list(self.candidates)
        if len(cands) <= 1:
            results = [self._probe_candidate(c, timeout=timeout) for c in cands]
        else:
            with ThreadPoolExecutor(max_workers=len(cands)) as pool:
                results = list(pool.map(lambda c: self._probe_candidate(c, timeout=timeout), cands))

        endpoints: list[dict[str, Any]] = []
        status: dict[str, Any] = {
            "primary_url": self.primary_base,
            "primary_model": self.primary_model,
            "primary_ok": False,
        }
        any_fb_ok = False
        first_fb_error = ""

        for cand, ok, err in results:
            key = cand["key"]
            endpoints.append(
                {
                    "key": key,
                    "base_url": cand["base_url"],
                    "model": cand["model"],
                    "ok": ok,
                    "active": key == self._active_key,
                    **({"error": err} if err else {}),
                }
            )
            if key == "primary":
                status["primary_ok"] = ok
                if err:
                    status["primary_error"] = err
            else:
                if ok:
                    any_fb_ok = True
                elif not first_fb_error:
                    first_fb_error = err

        if len(cands) > 1:
            fb_first = cands[1]
            status["fallback_url"] = self.fallback_base or fb_first["base_url"]
            status["fallback_model"] = self.fallback_model or fb_first["model"]
            status["fallback_ok"] = any_fb_ok
            if not any_fb_ok and first_fb_error:
                status["fallback_error"] = first_fb_error

        status["endpoints"] = endpoints
        with self._health_lock:
            self._health_cache = status
            self._health_checked_at = time.monotonic()
        return dict(status)


def extract_json_object(text: str) -> dict[str, Any] | None:
    """Safely extract the first JSON object from an LLM response string."""
    cleaned = re.sub(r"```(?:json)?\s*", "", text).replace("```", "").strip()
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if not match:
        return None
    try:
        parsed = json.loads(match.group(0))
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        return None
