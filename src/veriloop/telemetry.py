"""Langfuse observability wrapper and lightweight in-process Prometheus metrics."""

from __future__ import annotations

import threading
import time
from typing import Any

from veriloop.config import Settings
from veriloop.logging_setup import get_logger

logger = get_logger("veriloop.telemetry")


class MetricsRegistry:
    """Thread-safe counters and latency totals exposed via GET /metrics."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.queries_total = 0
        self.verify_total = 0
        self.grounded_total = 0
        self.partially_grounded_total = 0
        self.insufficient_records_total = 0
        self.sql_blocked_total = 0
        self.retries_total = 0
        self.rules_learned_total = 0
        self.rules_applied_total = 0
        self.latency_ms_sum = 0.0
        self.started_at = time.time()

    def record_query(
        self,
        status: str,
        iterations: int,
        rules_applied: int,
        learned_rule: bool,
        latency_ms: float,
    ) -> None:
        with self._lock:
            self.queries_total += 1
            if status == "grounded":
                self.grounded_total += 1
            elif status == "partially_grounded":
                self.partially_grounded_total += 1
            elif status == "insufficient_records":
                self.insufficient_records_total += 1
            elif status == "sql_blocked":
                self.sql_blocked_total += 1
            if iterations > 1:
                self.retries_total += iterations - 1
            self.rules_applied_total += rules_applied
            if learned_rule:
                self.rules_learned_total += 1
            self.latency_ms_sum += latency_ms

    def record_verify(self, latency_ms: float) -> None:
        with self._lock:
            self.verify_total += 1
            self.latency_ms_sum += latency_ms

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            avg_latency = (
                self.latency_ms_sum / max(1, self.queries_total + self.verify_total)
            )
            return {
                "uptime_seconds": round(time.time() - self.started_at, 1),
                "queries_total": self.queries_total,
                "verify_total": self.verify_total,
                "grounded_total": self.grounded_total,
                "partially_grounded_total": self.partially_grounded_total,
                "insufficient_records_total": self.insufficient_records_total,
                "sql_blocked_total": self.sql_blocked_total,
                "retries_total": self.retries_total,
                "rules_learned_total": self.rules_learned_total,
                "rules_applied_total": self.rules_applied_total,
                "avg_latency_ms": round(avg_latency, 2),
            }

    def render_prometheus(self) -> str:
        snap = self.snapshot()
        lines = [
            "# HELP veriloop_queries_total Total /query requests handled.",
            "# TYPE veriloop_queries_total counter",
            f"veriloop_queries_total {snap['queries_total']}",
            "# HELP veriloop_verify_total Total /verify requests handled.",
            "# TYPE veriloop_verify_total counter",
            f"veriloop_verify_total {snap['verify_total']}",
            "# HELP veriloop_grounded_total Fully grounded answers returned.",
            "# TYPE veriloop_grounded_total counter",
            f"veriloop_grounded_total {snap['grounded_total']}",
            "# HELP veriloop_insufficient_records_total Queries refused due to insufficient DB evidence.",
            "# TYPE veriloop_insufficient_records_total counter",
            f"veriloop_insufficient_records_total {snap['insufficient_records_total']}",
            "# HELP veriloop_sql_blocked_total Unsafe or schema-invalid SQL statements blocked.",
            "# TYPE veriloop_sql_blocked_total counter",
            f"veriloop_sql_blocked_total {snap['sql_blocked_total']}",
            "# HELP veriloop_thinking_retries_total Total iterative query rewrites triggered.",
            "# TYPE veriloop_thinking_retries_total counter",
            f"veriloop_thinking_retries_total {snap['retries_total']}",
            "# HELP veriloop_rules_learned_total Total ontology rules persisted from failed-then-fixed runs.",
            "# TYPE veriloop_rules_learned_total counter",
            f"veriloop_rules_learned_total {snap['rules_learned_total']}",
            "# HELP veriloop_avg_latency_ms Rolling average request latency in milliseconds.",
            "# TYPE veriloop_avg_latency_ms gauge",
            f"veriloop_avg_latency_ms {snap['avg_latency_ms']}",
        ]
        return "\n".join(lines) + "\n"


class LangfuseTracer:
    """Optional Langfuse v2 tracing client that degrades cleanly to no-op."""

    def __init__(self, settings: Settings) -> None:
        self.enabled = False
        self._client: Any = None
        if (
            settings.langfuse_enabled
            and settings.langfuse_public_key
            and settings.langfuse_secret_key
        ):
            try:
                from langfuse import Langfuse

                self._client = Langfuse(
                    public_key=settings.langfuse_public_key,
                    secret_key=settings.langfuse_secret_key,
                    host=settings.langfuse_host,
                )
                self.enabled = True
                logger.info("langfuse_connected", host=settings.langfuse_host)
            except Exception as exc:
                logger.warning("langfuse_init_failed", error=str(exc))

    def start_trace(self, trace_id: str, name: str, input_data: dict[str, Any]) -> Any:
        if not self.enabled or self._client is None:
            return None
        try:
            return self._client.trace(id=trace_id, name=name, input=input_data)
        except Exception as exc:
            logger.warning("langfuse_trace_failed", error=str(exc))
            return None

    def record_span(
        self,
        trace: Any,
        name: str,
        input_data: dict[str, Any] | None = None,
        output_data: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        if trace is None:
            return
        try:
            span = trace.span(name=name, input=input_data or {}, metadata=metadata or {})
            span.end(output=output_data or {})
        except Exception:
            pass

    def finish_trace(
        self,
        trace: Any,
        output_data: dict[str, Any],
        grounding_score: float,
    ) -> None:
        if trace is None:
            return
        try:
            trace.update(output=output_data)
            trace.score(name="grounding_score", value=grounding_score)
            self._client.flush()
        except Exception:
            pass
