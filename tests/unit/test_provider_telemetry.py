"""Deterministic tests for provider telemetry and run aggregation."""

from __future__ import annotations

import asyncio
import contextlib
import logging

from pydantic import BaseModel

from agent_first_browse.models import ModelClient, ProviderHealthTracker, invoke_with_failover
from agent_first_browse.models.failover import classify_provider_error
from agent_first_browse.telemetry import (
    RunTelemetry,
    extract_response_metadata,
    parse_event_lines,
    redact_diagnostic,
    run_telemetry,
)


class _Response:
    def __init__(self, content: str = "ok", **metadata):
        self.content = content
        self.response_metadata = metadata


class _Tiny(BaseModel):
    ok: bool


class _Client:
    def __init__(self, *, raw="ok", strict="ok"):
        self.raw = raw
        self.strict = strict
        self.calls = []

    def with_structured_output(self, schema):
        parent = self

        class _Structured:
            async def ainvoke(self, messages):
                parent.calls.append("strict")
                if parent.strict == "malformed":
                    raise ValueError("validation error: invalid structured output")
                if parent.strict != "ok":
                    raise RuntimeError(parent.strict)
                return _Response('{"ok":true}')

        return _Structured()

    async def ainvoke(self, messages):
        self.calls.append("raw")
        if self.raw != "ok":
            raise RuntimeError(self.raw)
        return _Response('{"ok":true}', token_usage={"input_tokens": 4, "output_tokens": 2}, request_id="req-1")


def _model(name: str, client: _Client, provider: str = "test"):
    return ModelClient(name=name, client=client, provider=provider, pipeline="text")


def test_run_telemetry_aggregates_provider_attempts_and_repairs():
    telemetry = RunTelemetry("run-test")
    telemetry.record({
        "event": "provider_attempt", "provider": "a", "model": "m",
        "capability": "text", "purpose": "worker_decision", "result": "success",
        "latency_ms": 10, "total_tokens": 6,
    })
    telemetry.record({
        "event": "provider_attempt", "provider": "a", "model": "m",
        "capability": "text", "purpose": "structured_repair", "result": "success",
        "latency_ms": 20, "repair_number": 1,
    })
    summary = telemetry.summary()
    assert summary["counts"] == {
        "text_calls": 2, "vision_calls": 0, "audio_calls": 0,
        "repair_calls": 1, "capability_probes": 0,
    }
    assert summary["providers"]["a/m"]["successes"] == 2
    assert summary["providers"]["a/m"]["total_tokens"] == 6


def test_response_metadata_is_nullable_and_normalized():
    metadata = extract_response_metadata(
        _Response(token_usage={"input_tokens": 4, "output_tokens": 2}, request_id="req-1")
    )
    assert metadata["request_id"] == "req-1"
    assert metadata["input_tokens"] == 4
    assert metadata["output_tokens"] == 2
    assert metadata["total_tokens"] == 6
    assert extract_response_metadata(object())["request_id"] is None


def test_diagnostic_redaction_removes_credentials_and_sensitive_headers():
    value = redact_diagnostic(
        "Authorization: Bearer sk-live-secret; gsk_provider-secret; cookie=session-value"
    )
    assert "sk-live-secret" not in value
    assert "gsk_provider-secret" not in value
    assert "session-value" not in value
    assert "<redacted>" in value


def test_failover_emits_contextual_success_and_actual_usage(caplog):
    client = _model("test-text:model:0", _Client())
    health = ProviderHealthTracker()
    with run_telemetry(
        "run-42", survey_attempt_id="survey-1", browser_step_id="step-3",
        snapshot_revision="snap-3", evidence_fingerprint="evidence-3",
    ) as telemetry, caplog.at_level(logging.INFO, logger="model_registry"):
        response, used = asyncio.run(
            invoke_with_failover(
                [client], ["hello"], health=health,
                purpose="worker_decision",
            )
        )
    assert response is not None and used == client.name
    event = telemetry.events[-1]
    assert event["run_id"] == "run-42"
    assert event["survey_attempt_id"] == "survey-1"
    assert event["browser_step_id"] == "step-3"
    assert event["capability"] == "text"
    assert event["purpose"] == "worker_decision"
    assert event["request_id"] == "req-1"
    assert event["total_tokens"] == 6
    assert event["rate_limit"] == {}
    assert "PROVIDER_ATTEMPT_EVENT" in caplog.text


def test_repair_event_is_linked_before_failover():
    repairing = _model("test-text:model:0", _Client(strict="malformed", raw="repair failure"))
    fallback = _model("test-text:model:1", _Client())
    with run_telemetry("run-repair") as telemetry:
        asyncio.run(
            invoke_with_failover(
                [repairing, fallback], ["hello"], _Tiny,
                health=ProviderHealthTracker(), purpose="worker_decision",
            )
        )
    events = telemetry.events
    assert events[0]["purpose"] == "worker_decision"
    assert events[0]["result"] == "failure"
    assert events[1]["purpose"] == "structured_repair"
    assert events[1]["repair_number"] == 1
    assert events[1]["result"] == "failure"
    assert events[1]["request_group_id"] == events[0]["request_group_id"]
    assert events[-1]["failover_from"] == repairing.name
    assert events[-1]["failover_to"] == fallback.name


def test_rate_limit_attempt_is_recorded_with_provider_pressure_fields():
    client = _model("test-text:model:0", _Client(raw="429 rate limit"))
    with run_telemetry("run-rate-limit") as telemetry, contextlib.suppress(RuntimeError):
        asyncio.run(
            invoke_with_failover(
                [client], ["hello"], health=ProviderHealthTracker(),
                total_timeout_seconds=1,
            )
        )
    event = telemetry.events[-1]
    assert event["failure_class"] == "RATE_LIMIT"
    assert event["rate_limited"] is True
    assert event["health_after"]["cooldown_active"] is True


def test_run_telemetry_context_isolated_after_exit():
    with run_telemetry("run-context") as telemetry:
        assert telemetry.run_id == "run-context"
    assert telemetry.events == []


def test_provider_error_classification_distinguishes_auth_and_dead_model():
    class _Error(Exception):
        def __init__(self, status_code, message):
            super().__init__(message)
            self.status_code = status_code

    assert classify_provider_error(_Error(401, "unauthorized"))[0] == "AUTHENTICATION"
    assert classify_provider_error(_Error(404, "model not found"))[0] == "MODEL_NOT_FOUND"


def test_capability_probes_are_counted_separately_from_inference():
    telemetry = RunTelemetry("run-probe")
    telemetry.record({
        "provider": "a", "model": "m", "capability": "text",
        "capability_probe": True, "result": "success",
    })
    summary = telemetry.summary()
    assert summary["counts"]["capability_probes"] == 1
    assert summary["counts"]["text_calls"] == 0


def test_log_parser_extracts_legacy_and_normalized_events_without_eval():
    events, candidates, malformed = parse_event_lines([
        'INFO MODEL_ATTEMPT_EVENT {"event":"provider_attempt","run_id":"r","result":"success"}',
        'INFO PROVIDER_CANDIDATE_EVENT {"event":"provider_candidate","selected":false}',
        'INFO PROVIDER_ATTEMPT_EVENT {not-json}',
    ])
    assert len(events) == 1
    assert events[0]["capability"] == "text"
    assert events[0]["latency_ms"] is None
    assert len(candidates) == 1
    assert malformed == 1
