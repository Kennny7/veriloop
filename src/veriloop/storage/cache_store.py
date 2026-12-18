"""Redis cache with transparent in-memory TTL fallback for local/CI mode."""

from __future__ import annotations

import json
import threading
import time
from typing import Any

from veriloop.config import Settings
from veriloop.logging_setup import get_logger

logger = get_logger("veriloop.cache")


class CacheStore:
    """Caches hot ontology rules, query fingerprints, and ephemeral tokens."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._redis: Any = None
        self._memory: dict[str, tuple[float, str]] = {}
        self._lock = threading.Lock()
        self.backend_name = "memory"

        if not settings.is_local_mode:
            try:
                import redis

                client = redis.Redis.from_url(settings.redis_url, decode_responses=True)
                client.ping()
                self._redis = client
                self.backend_name = "redis"
                logger.info("redis_connected", url=settings.redis_url)
            except Exception as exc:
                logger.warning("redis_unavailable_fallback_memory", error=str(exc))

    def get_json(self, key: str) -> Any | None:
        if self._redis is not None:
            try:
                raw = self._redis.get(key)
                return json.loads(raw) if raw else None
            except Exception:
                return None
        with self._lock:
            entry = self._memory.get(key)
            if not entry:
                return None
            expires_at, raw = entry
            if expires_at and time.time() > expires_at:
                del self._memory[key]
                return None
            return json.loads(raw)

    def set_json(self, key: str, value: Any, ttl_seconds: int = 300) -> None:
        raw = json.dumps(value, default=str)
        if self._redis is not None:
            try:
                self._redis.setex(key, ttl_seconds, raw)
                return
            except Exception:
                pass
        with self._lock:
            self._memory[key] = (time.time() + ttl_seconds, raw)

    def delete(self, key: str) -> None:
        if self._redis is not None:
            try:
                self._redis.delete(key)
                return
            except Exception:
                pass
        with self._lock:
            self._memory.pop(key, None)

    def health(self) -> dict[str, Any]:
        ok = True
        if self._redis is not None:
            try:
                self._redis.ping()
            except Exception:
                ok = False
        return {"backend": self.backend_name, "ok": ok}
