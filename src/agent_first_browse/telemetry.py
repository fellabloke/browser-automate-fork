"""Small, credential-redacted telemetry primitives for model calls.

The model layer owns request semantics; this module owns only event shape,
run-local aggregation, and the current async execution context.  Provider
metadata is deliberately nullable because LangChain/provider adapters do not
expose the same fields for every response.
"""

from __future__ import annotations

import contextlib
import contextvars
import json
import logging
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

_CONTEXT: contextvars.ContextVar[dict[str, str]] = contextvars.ContextVar(
    "agent_telemetry_context", default=None
)
_RUN: contextvars.ContextVar[RunTelemetry | None] = contextvars.ContextVar(
    "agent_run_telemetry", default=None
)

_SECRET_RE = re.compile(
    r"(?i)(?:authorization\s*[:=]\s*(?:bearer\s+)?|cookie\s*[:=]\s*|"
    r"(?:gsk_|nvapi-|csk-|cfut_|sk-|AIza)[A-Za-z0-9_.-]+)"
    r"[^;\s,]*"
)


def redact_diagnostic(value: Any, limit: int = 500) -> str:
    """Return a compact diagnostic with common credential/header values removed."""
    compact = re.sub(r"\s+", " ", str(value or "")).strip()
    compact = _SECRET_RE.sub("<redacted>", compact)
    return compact[:max(1, int(limit))]


def _number(value: Any) -> int | None:
    try:
        return max(0, int(value)) if value is not None else None
    except (TypeError, ValueError):
        return None


def extract_response_metadata(response: Any) -> dict[str, Any]:
    """Extract only provider metadata that is actually present on a response."""
    if response is None:
        return {
            "request_id": None, "input_tokens": None,
            "output_tokens": None, "total_tokens": None,
            "rate_limit": {},
        }
    metadata: dict[str, Any] = {}
    for attr in ("response_metadata", "usage_metadata", "additional_kwargs"):
        value = getattr(response, attr, None)
        if isinstance(value, dict):
            metadata.update(value)

    request_id = None
    for key in ("request_id", "requestId", "id", "x-request-id"):
        if metadata.get(key) is not None:
            request_id = str(metadata[key])[:160]
            break

    usage: dict[str, Any] = {}
    for key in ("usage", "token_usage", "usage_metadata"):
        value = metadata.get(key)
        if isinstance(value, dict):
            usage.update(value)
    if not usage and any(key in metadata for key in ("input_tokens", "output_tokens", "prompt_tokens", "completion_tokens")):
        usage = metadata
    input_tokens = _number(
        usage.get("input_tokens", usage.get("prompt_tokens", usage.get("inputTokens")))
    )
    output_tokens = _number(
        usage.get("output_tokens", usage.get("completion_tokens", usage.get("outputTokens")))
    )
    total_tokens = _number(usage.get("total_tokens", usage.get("totalTokens")))
    if total_tokens is None and input_tokens is not None and output_tokens is not None:
        total_tokens = input_tokens + output_tokens

    rate_limit = metadata.get("rate_limit")
    if not isinstance(rate_limit, dict):
        rate_limit = {
            key: metadata[key]
            for key in (
                "retry_after", "retry-after", "x-ratelimit-remaining",
                "x-ratelimit-reset", "ratelimit-remaining", "ratelimit-reset",
            )
            if key in metadata
        }
    return {
        "request_id": request_id,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
        "rate_limit": rate_limit,
    }


def _percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * fraction)))
    return round(ordered[index], 2)


@dataclass
class RunTelemetry:
    """Bounded in-memory event accumulator for one browser run."""

    run_id: str
    events: list[dict[str, Any]] = field(default_factory=list)
    candidate_events: list[dict[str, Any]] = field(default_factory=list)

    def record(self, event: dict[str, Any]) -> None:
        self.events.append(dict(event))

    def record_candidate(self, event: dict[str, Any]) -> None:
        self.candidate_events.append(dict(event))

    def summary(self) -> dict[str, Any]:
        counts = {
            "text_calls": 0, "vision_calls": 0, "audio_calls": 0,
            "repair_calls": 0, "capability_probes": 0,
        }
        providers: dict[str, dict[str, Any]] = {}
        failovers = 0
        total_latency = 0.0
        known_tokens = 0
        unknown_token_calls = 0
        unchanged = 0
        for event in self.events:
            capability = str(event.get("capability") or "unknown")
            purpose = str(event.get("purpose") or "")
            if capability in {"text", "vision", "audio"} and not event.get("capability_probe"):
                counts[f"{capability}_calls"] += 1
            if event.get("capability_probe"):
                counts["capability_probes"] += 1
            if purpose in {"structured_repair", "request_size_retry"} or int(event.get("repair_number", 0) or 0) > 0:
                counts["repair_calls"] += 1
            if event.get("failover_from"):
                failovers += 1
            if event.get("evidence_changed_since_prior_call") is False:
                unchanged += 1
            latency = event.get("latency_ms")
            if isinstance(latency, (int, float)):
                total_latency += float(latency)
            total = _number(event.get("total_tokens"))
            if total is None:
                unknown_token_calls += 1
            else:
                known_tokens += total
            key = f"{event.get('provider') or 'unknown'}/{event.get('model') or 'unknown'}"
            item = providers.setdefault(key, {
                "attempts": 0, "successes": 0, "failures": 0,
                "timeouts": 0, "rate_limits": 0, "repairs": 0,
                "latencies_ms": [], "total_latency_ms": 0.0,
                "total_tokens": 0, "unknown_token_calls": 0,
            })
            item["attempts"] += 1
            if event.get("result") == "success":
                item["successes"] += 1
            elif event.get("result") == "failure":
                item["failures"] += 1
            if event.get("timeout"):
                item["timeouts"] += 1
            if event.get("rate_limited"):
                item["rate_limits"] += 1
            if purpose in {"structured_repair", "request_size_retry"}:
                item["repairs"] += 1
            if isinstance(latency, (int, float)):
                item["latencies_ms"].append(float(latency))
                item["total_latency_ms"] += float(latency)
            if total is None:
                item["unknown_token_calls"] += 1
            else:
                item["total_tokens"] += total

        for item in providers.values():
            values = item.pop("latencies_ms")
            item["p50_latency_ms"] = _percentile(values, 0.50)
            item["p95_latency_ms"] = _percentile(values, 0.95)
            item["total_latency_ms"] = round(item["total_latency_ms"], 2)
        return {
            "run_id": self.run_id,
            "counts": counts,
            "providers": providers,
            "failovers": failovers,
            "candidate_skips": sum(not bool(e.get("selected")) for e in self.candidate_events),
            "total_latency_ms": round(total_latency, 2),
            "known_total_tokens": known_tokens,
            "unknown_token_calls": unknown_token_calls,
            "unchanged_evidence_calls": unchanged,
        }

    def human_summary(self) -> str:
        summary = self.summary()
        counts = summary["counts"]
        lines = [
            "Provider summary",
            f"Text calls: {counts['text_calls']}",
            f"Vision calls: {counts['vision_calls']}",
            f"Repair calls: {counts['repair_calls']}",
            f"Capability probes: {counts['capability_probes']}",
        ]
        for name, item in summary["providers"].items():
            lines.extend([
                name,
                f"  attempts: {item['attempts']}",
                f"  successes: {item['successes']}",
                f"  failures: {item['failures']}",
                f"  timeouts: {item['timeouts']}",
                f"  rate limits: {item['rate_limits']}",
                f"  p50/p95 latency: {item['p50_latency_ms']}/{item['p95_latency_ms']} ms",
            ])
        lines.append(f"Failovers: {summary['failovers']}")
        lines.append(f"Repeated unchanged evidence: {summary['unchanged_evidence_calls']}")
        return "\n".join(lines)


@contextlib.contextmanager
def run_telemetry(
    run_id: str,
    *,
    survey_attempt_id: str = "",
    browser_step_id: str = "",
    snapshot_revision: str = "",
    evidence_fingerprint: str = "",
) -> Iterator[RunTelemetry]:
    """Install run and browser context for all async model calls in the scope."""
    telemetry = RunTelemetry(str(run_id))
    context = {
        "run_id": str(run_id), "survey_attempt_id": str(survey_attempt_id),
        "browser_step_id": str(browser_step_id), "snapshot_revision": str(snapshot_revision),
        "evidence_fingerprint": str(evidence_fingerprint),
    }
    context_token = _CONTEXT.set(context)
    run_token = _RUN.set(telemetry)
    try:
        yield telemetry
    finally:
        _RUN.reset(run_token)
        _CONTEXT.reset(context_token)


def start_run(
    run_id: str,
    *,
    survey_attempt_id: str = "",
    browser_step_id: str = "",
    snapshot_revision: str = "",
    evidence_fingerprint: str = "",
) -> tuple[RunTelemetry, tuple[contextvars.Token, contextvars.Token]]:
    """Start a run context for runners whose body is not easily re-indented."""
    telemetry = RunTelemetry(str(run_id))
    context = {
        "run_id": str(run_id), "survey_attempt_id": str(survey_attempt_id),
        "browser_step_id": str(browser_step_id), "snapshot_revision": str(snapshot_revision),
        "evidence_fingerprint": str(evidence_fingerprint),
    }
    return telemetry, (_CONTEXT.set(context), _RUN.set(telemetry))


def stop_run(tokens: tuple[contextvars.Token, contextvars.Token]) -> None:
    """Reset a context created by :func:`start_run`."""
    context_token, run_token = tokens
    _RUN.reset(run_token)
    _CONTEXT.reset(context_token)


def current_context() -> dict[str, str]:
    return dict(_CONTEXT.get() or {})


def current_run() -> RunTelemetry | None:
    return _RUN.get()


def _with_context(event: dict[str, Any]) -> dict[str, Any]:
    context = current_context()
    for key in ("run_id", "survey_attempt_id", "browser_step_id", "snapshot_revision", "evidence_fingerprint"):
        if key not in event or event[key] in (None, ""):
            event[key] = context.get(key, "")
    return event


def emit_provider_event(event: dict[str, Any], logger: logging.Logger | None = None) -> dict[str, Any]:
    """Record and emit one stable, JSON-serializable provider event."""
    normalized = _with_context(dict(event))
    normalized.setdefault("event", "provider_attempt")
    normalized.setdefault("result", "failure")
    normalized.setdefault("failure_class", None)
    normalized.setdefault("capability", "unknown")
    normalized.setdefault("purpose", "unknown")
    normalized.setdefault("attempt_number", 0)
    normalized.setdefault("repair_number", 0)
    normalized.setdefault("timeout", False)
    normalized.setdefault("rate_limited", False)
    normalized.setdefault("cooldown_active", False)
    normalized.setdefault("cache_hit", False)
    normalized.setdefault("capability_probe", False)
    normalized["sanitized_diagnostic"] = redact_diagnostic(normalized.get("sanitized_diagnostic", ""))
    telemetry = current_run()
    if telemetry is not None:
        telemetry.record(normalized)
    target = logger or logging.getLogger("model_registry")
    target.info("PROVIDER_ATTEMPT_EVENT %s", json.dumps(normalized, separators=(",", ":"), ensure_ascii=False, default=str))
    return normalized


def emit_candidate_event(event: dict[str, Any], logger: logging.Logger | None = None) -> dict[str, Any]:
    normalized = _with_context(dict(event))
    normalized.setdefault("event", "provider_candidate")
    normalized["reason"] = redact_diagnostic(normalized.get("reason", ""), 160)
    telemetry = current_run()
    if telemetry is not None:
        telemetry.record_candidate(normalized)
    target = logger or logging.getLogger("model_registry")
    target.info("PROVIDER_CANDIDATE_EVENT %s", json.dumps(normalized, separators=(",", ":"), ensure_ascii=False, default=str))
    return normalized


def summarize_events(events: list[dict[str, Any]], run_id: str = "") -> dict[str, Any]:
    telemetry = RunTelemetry(run_id or str((events[0] if events else {}).get("run_id", "")))
    for event in events:
        telemetry.record(event)
    return telemetry.summary()


def parse_event_lines(lines: Any) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    """Extract provider events from formatted logs without evaluating log text."""
    events: list[dict[str, Any]] = []
    candidates: list[dict[str, Any]] = []
    malformed = 0
    markers = ("PROVIDER_ATTEMPT_EVENT ", "MODEL_ATTEMPT_EVENT ", "PROVIDER_CANDIDATE_EVENT ")
    for line in lines:
        marker = next((item for item in markers if item in line), None)
        if marker is None:
            continue
        payload = line.split(marker, 1)[1].strip()
        try:
            record = json.JSONDecoder().raw_decode(payload)[0]
        except (ValueError, TypeError):
            malformed += 1
            continue
        if not isinstance(record, dict):
            malformed += 1
        elif marker.endswith("CANDIDATE_EVENT "):
            candidates.append(record)
        else:
            if "result" not in record:
                classification = str(record.get("classification") or "UNKNOWN")
                role = str(record.get("role") or "")
                record["result"] = "success" if classification == "SUCCESS" else "failure"
                record["failure_class"] = None if classification == "SUCCESS" else classification
                record["capability"] = "vision" if role in {"VISION", "CAPTCHA"} else "text"
                record["purpose"] = "vision_diagnosis" if role in {"VISION", "CAPTCHA"} else "worker_decision"
                record["attempt_number"] = record.get("attempt", 0)
                record["repair_number"] = 0
                record["latency_ms"] = record.get("elapsed_ms")
                record["timeout"] = classification == "TIMEOUT"
                record["rate_limited"] = classification in {"RATE_LIMIT", "QUOTA"}
            record.setdefault("capability", "text")
            record.setdefault("purpose", "unknown")
            record.setdefault("latency_ms", None)
            record.setdefault("timeout", False)
            record.setdefault("rate_limited", False)
            record.setdefault("repair_number", 0)
            events.append(record)
    return events, candidates, malformed


__all__ = [
    "RunTelemetry", "current_context", "current_run", "emit_candidate_event",
    "emit_provider_event", "extract_response_metadata", "parse_event_lines",
    "redact_diagnostic", "run_telemetry", "start_run", "stop_run",
    "summarize_events",
]
