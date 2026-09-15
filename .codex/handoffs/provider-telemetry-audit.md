# 1. HANDOFF METADATA

- Task: provider telemetry and Codex/development-agent efficiency audit
- Audit completed: 2026-09-15 (time not captured)
- Revision: `1c223743b851975be374b4b05d2d6b6a11df1a46`
- Repository root: `/home/fellabloke/Attapoll/Agent-first-ide`
- Git status during audit: clean; no relevant audited files had uncommitted modifications.
- Scope: canonical primary browser-agent runtime, provider/model routing and diagnostics, deterministic tests/scripts, and development-agent workflow. Promotion's separate supervisor model path was noted but not unified.

# 2. EXECUTIVE SUMMARY

- The active model path is `run_brain` → `ModelRegistry` → text probe/warmup → role chains → `invoke_with_failover`; vision is lazy and uses the same failover layer.
- `MODEL_ATTEMPT_EVENT` is a useful starting point, but it lacks a reliable run correlation, normalized purpose/capability, selection skips, health transitions, repair-success events, failover links, and provider metadata.
- `PROCESS_RUN_ID` is created at `failover.py` import time, while `BrainState.run_id` is created later in `run_brain`; event/run correlation is therefore not guaranteed.
- Health persistence already tracks latency, failures, cooldowns, quota estimates, malformed output, repair counts, and probe freshness, but it is state, not an auditable per-request history.
- Startup text probes are deduplicated and cached; they still create a fresh concurrent burst per uncached provider/model/pipeline combination. Vision probing is correctly deferred until demand.
- Same-model structured repair precedes failover, but successful repairs are not emitted as separate attempt events, so repair cost and latency are undercounted.
- Browser-induced waste and provider-infrastructure waste cannot currently be separated because model events lack browser step, snapshot revision, evidence fingerprint, and purpose.
- Development-agent usage is lost mainly through repeated architecture/log rediscovery: large plain-text logs have no compact parser, and no task-local brief/evidence cache is supported.
- Implement P0 telemetry context/events/metadata/summary first, then P1 candidate skips, browser-state correlation, deterministic log compaction, and regression fixtures before changing routing policy.

# 3. CONFIRMED RUNTIME PATH

```text
agent.sh / Start-Agent.ps1 / agent-browse
  → agent_first_browse.cli.main
  → agent_first_browse.agent.graph.run_brain
  → launch_browser
  → ModelRegistry.get_instance
  → concurrent run_warmup + registry.probe_and_prune(probe_vision=False)
  → get_text_chain / get_worker_chain / get_auxiliary_chain
  → graph nodes and workers
  → deterministic action paths or invoke_with_failover
  → lazy ensure_vision_capability + vision invoke when needed
  → health/cooldown updates and bounded retry/failover
  → Overwatch verification/commit
  → fresh perception/state update
  → finalize/checkpoint/logs
```

Important stages:

- [`cli.py`](/home/fellabloke/Attapoll/Agent-first-ide/src/agent_first_browse/cli.py): parses `run`, loads environment, calls `run_brain`.
- [`agent/graph.py`](/home/fellabloke/Attapoll/Agent-first-ide/src/agent_first_browse/agent/graph.py): `run_brain` launches browser, initializes registry, joins warmup/probe, builds chains, runs LangGraph, and finalizes.
- [`models/providers.py`](/home/fellabloke/Attapoll/Agent-first-ide/src/agent_first_browse/models/providers.py): constructs provider SDK/LangChain clients and stable provider/model/credential metadata.
- [`models/registry.py`](/home/fellabloke/Attapoll/Agent-first-ide/src/agent_first_browse/models/registry.py): owns the public registry, pipelines, probe gates, health tracker, and circuit breaker.
- [`models/probes.py`](/home/fellabloke/Attapoll/Agent-first-ide/src/agent_first_browse/models/probes.py): selects one representative per provider/base-model/pipeline, reuses fresh probe cache, prunes dead/incapable combinations, and seeds latency.
- [`models/routing.py`](/home/fellabloke/Attapoll/Agent-first-ide/src/agent_first_browse/models/routing.py): orders candidates by configured role priority, tier, health-informed expected cost, quota penalty, and sort priority.
- [`models/failover.py`](/home/fellabloke/Attapoll/Agent-first-ide/src/agent_first_browse/models/failover.py): `invoke_with_failover` filters health/quota/cooldown state, applies bounded timeouts and attempts, invokes strict or JSON mode, performs same-model repair, and advances failover.
- [`models/health.py`](/home/fellabloke/Attapoll/Agent-first-ide/src/agent_first_browse/models/health.py): persists per-identity reliability, latency, quota ledger, cooldown, schema blacklist, hard-dead, and repair state.
- [`workers/decision.py`](/home/fellabloke/Attapoll/Agent-first-ide/src/agent_first_browse/workers/decision.py): deterministic survey fast paths, worker text calls, coordinate correction, and liveness model-call accounting.
- [`perception/vision.py`](/home/fellabloke/Attapoll/Agent-first-ide/src/agent_first_browse/perception/vision.py): demand-based vision, screenshot acquisition, vision cache, visual diagnosis, and model invocation.
- `agent_first_browse.cognition.*` and `verification/outcome.py`: planner, PRM, reality, consensus, critics, and outcome judge use the shared invocation callback, but do not consistently identify purpose.
- `verification.Overwatch`: remains the action verification/commit authority after model proposals.

# 4. FILES INSPECTED

- `AGENTS.md`: canonical ownership, failover/repair, survey, logging, and deterministic-validation invariants.
- `ARCHITECTURE.md`: active package boundaries and runtime path.
- `skills-lock.json`: repository skill set and locked sources.
- `src/agent_first_browse/cli.py`: command startup.
- `src/agent_first_browse/agent/graph.py`: browser/model initialization, graph execution, finalization, and run ID creation.
- `src/agent_first_browse/logging.py`: stream/file logging; timestamped plain-text run files.
- `src/agent_first_browse/models/{schemas,providers,registry,routing,probes,failover,health}.py`: client metadata, construction, selection, probing, invocation, and health state.
- `src/agent_first_browse/workers/decision.py`: worker call purposes, deterministic paths, vision correction, and liveness counters.
- `src/agent_first_browse/perception/vision.py`: lazy vision probe, cache, and visual calls.
- `src/agent_first_browse/agent/state.py`: `BrainState` run/survey/browser state and existing counters.
- `src/agent_first_browse/survey/outcomes.py`: durable provider outcome learning, distinct from model health.
- `scripts/diagnostics/verify_runtime.py`, `scripts/README.md`, `scripts/check.sh`: current diagnostics and validation workflow.
- `tests/unit/test_model_probes.py`, `tests/unit/test_model_failover.py`, related model/health/routing tests: deterministic provider behavior seams.
- `tests/regression/test_vision.py`, `test_survey_speed.py`, lifecycle/handoff tests: vision, deterministic browser paths, and survey call-budget behavior.
- `docs/project/project-goal.md` and `docs/project/autonomous-survey-agent-engineering-prompt.md`: future telemetry/evaluation intent and observability constraints.
- Sample `logs/run_*.log`: confirmed current event shape and absence of automatic aggregation.

# 5. EXISTING PROVIDER TELEMETRY

- `models/failover.py::attempt_event`: structured JSON embedded in prose log lines as `MODEL_ATTEMPT_EVENT`. It is per ordinary attempt and includes provider, model, role, credential fingerprint, attempt, timeout, elapsed time, classification, HTTP status when extractable, sanitized diagnostic, and repair flags. Useful but incomplete.
- `models/probes.py::probe_and_prune`: prose logs for capability-probe count, cache reuse, capable/dead/incapable/transient/timeout results, elapsed time, JSON rescue, pruning, and retention. Per probe combination; no normalized event or run summary.
- `models/health.py::ProviderHealthTracker`: persisted JSON state in `persistence/model_health.json` with call/failure totals, EWMA latency, failure probability, cooldowns, quota ledger, malformed output, repair counts, schema blacklist, hard-dead state, and last failure class. Per identity/state, not per event.
- `perception/vision.py`: prose diagnostics for consult reason, chain, screenshot readiness, cache hits, selected model, response latency, visual verdict, and pre-call screenshot failure. Per consult; no unified event.
- `agent/graph.py` and cognition/verification modules: prose diagnostics for chains, liveness, graph nodes, browser/recovery/Overwatch outcomes, and final status. Per run/step in places, but not normalized.
- `survey/outcomes.py`: durable cycle/provider outcome records for survey completion, screen-out, entry, abandonment, elapsed seconds, questions, and reward. This is survey outcome learning, not provider inference telemetry.
- `logging.py`: one stdout handler and optional timestamped file handler. Files are ordinary formatted text; no JSONL sink, aggregation, or redaction policy beyond failover diagnostic compaction.

# 6. TELEMETRY GAPS

## Provider/model identity and purpose

- **TEL-001 — P0 — confirmed.** Events use `PROCESS_RUN_ID`, not guaranteed `BrainState.run_id`. Evidence: `failover.py::PROCESS_RUN_ID` is initialized at import; `graph.py::run_brain` later creates `thread_id`. Affected: `models/failover.py`, `agent/graph.py`. Desired: one run-scoped context using the actual run ID.
- **TEL-002 — P0 — confirmed.** Events have `role` but no normalized capability/purpose. Evidence: `attempt_event` records role; planner, PRM, reality, consensus, critics, outcome judge, worker, vision, and repair calls share the callback with inconsistent labels. Affected: failover and call sites. Desired: controlled `capability` and `purpose` fields.
- **TEL-003 — P1 — confirmed.** Skipped candidates and selection reasons are absent. Evidence: routing/health filters candidates for chronic failure, quota, cooldown, timeout family, schema blacklist, cache, and hard-dead state but emit no joinable selection event. Desired: bounded candidate/skip events.

## Timing, failures, retry, repair, and failover

- **TEL-004 — P0 — partial.** Probe timing and inference timing use different prose/event formats. Desired: common `started_at`, `latency_ms`, and result fields for probes and requests.
- **TEL-005 — P0 — confirmed.** Repair success is not emitted as a separate attempt. Evidence: malformed/schema failure emits an event, but successful `invoke_json_mode` returns directly. Desired: repair number, latency, result, and relationship to original request.
- **TEL-006 — P0 — confirmed.** Failover links are implicit. Evidence: adjacent attempts can be ordered, but no `failover_from`/`failover_to` or attempt-group ID exists. Desired: explicit request/attempt group and next candidate link.
- **TEL-007 — P1 — partial.** Authentication and model-not-found outcomes are not consistently normalized in ordinary calls. Probe has local `dead`; failover mainly reports `HTTP_ERROR`/`UNKNOWN`. Desired: preserve existing classes and add narrowly scoped `AUTHENTICATION`/`MODEL_NOT_FOUND` if classification evidence supports them.
- **TEL-008 — P1 — confirmed.** Retry number is ambiguous. Existing `attempt` is failover attempt; repair, request-size retry, and JSON rescue are not independently numbered. Desired: separate `attempt_number`, `repair_number`, and request-group ID.

## Rate limits, health, and capability probes

- **TEL-009 — P0 — confirmed.** Cooldown/quota state before and after a request is absent from events. Desired: compact health-before/after and `cooldown_active`, `rate_limited`, and transition reason.
- **TEL-010 — P0 — confirmed.** Probe cache/hard-dead reuse is not represented in normalized telemetry. Desired: cache-hit and capability-probe fields plus candidate skip reason.
- **TEL-011 — P1 — confirmed.** Circuit-breaker denials and health mutations are prose-only. Desired: blocked event or selection reason without issuing a provider request.

## Tokens, cost, and provider metadata

- **TEL-012 — P0 — confirmed.** Only estimated input tokens are recorded in the local quota ledger; actual input/output/total tokens are not extracted from responses. Desired: nullable actual usage fields; keep estimates explicitly named.
- **TEL-013 — P1 — confirmed.** Request IDs, retry-after, and rate-limit headers are not captured. Evidence: `_extract_provider_error_metadata` extracts status/body diagnostics only; provider response metadata is otherwise ignored. Desired: capture only SDK/provider metadata that exists, without secrets.
- **TEL-014 — P2 — confirmed.** Cost is not reliably available generically. Desired: no cost claim unless a configured/versioned pricing table exists; otherwise report unknown.

## Browser-state association and run aggregation

- **TEL-015 — P0 — confirmed.** Model events lack survey attempt ID, browser step ID, snapshot revision, and evidence fingerprint. Desired: attach compact state context/hashes to separate browser-induced from provider-induced waste.
- **TEL-016 — P0 — confirmed.** No automatic per-run provider summary exists. Desired: in-memory accumulator and concise JSON/human summary at finalization.
- **TEL-017 — P1 — confirmed.** Unchanged-evidence/redundant inference is not directly measurable. Vision has a cache but only logs cache hits; deterministic decisions that avoid calls are not counted. Desired: evidence fingerprint comparison and explicit deduplication indicators.
- **TEL-018 — P2 — conditional.** Promotion supervisor calls bypass primary registry telemetry. Desired: either explicitly scope them out of the primary report or instrument them in a separate promotion telemetry phase.

# 7. PROVIDER/MODEL INEFFICIENCIES

- **PROV-001 — P1 — confirmed.** Fresh processes issue one concurrent probe per uncached provider/base-model/pipeline combination. Path: `run_brain` → `probe_and_prune`. Impact: startup burst and quota pressure. Direction: retain cache/dead pruning; measure probe cost first, then consider lazy text probing only if evaluation proves safe. Confidence: high.
- **PROV-002 — P1 — confirmed.** Probe cache and hard-dead filtering avoid calls but are not visible as candidate decisions. Path: `probes.py` + `health.py`. Impact: cannot prove avoided work or identify stale cache policy. Direction: instrument skips before changing TTL. Confidence: high.
- **PROV-003 — P0 — confirmed.** Successful same-model structured repairs are undercounted. Path: `failover.py` repair branches and Cloudflare native adapter. Impact: repair cost/latency hidden; failover value mismeasured. Direction: emit linked repair events. Confidence: high.
- **PROV-004 — P1 — strongly supported.** Repeated inference on unchanged browser evidence is possible in recovery/graph loops, but not measurable. Path: `workers/decision.py`, graph routing, cognition calls. Impact: unknown provider/browser waste. Direction: add evidence fingerprints and purpose-level counts before deduplicating. Confidence: medium.
- **PROV-005 — P1 — confirmed.** Auxiliary/cognitive calls can be mixed with worker calls in reports because purpose is not consistently passed. Path: cognition modules and shared callback. Impact: expensive critical-path and support traffic cannot be compared. Direction: explicit purpose at call sites. Confidence: high.
- **PROV-006 — P1 — confirmed protection, measurement gap.** Vision is lazy and cached, but ineffective recovery deliberately bypasses the cache. Path: `perception/vision.py`. Impact: intentional repeated vision may be confused with waste. Direction: record cache bypass reason and evidence change; do not remove safety escalation without evaluation. Confidence: high.
- **PROV-007 — P1 — confirmed protection, measurement gap.** Cooldown/quota filtering prevents some retries, but skipped candidates and blocked calls are not reported. Path: `failover.py` + `health.py`. Direction: instrument decisions while preserving cooldown behavior. Confidence: high.
- **PROV-008 — P2 — conditional.** Promotion's separate clients may create untracked provider traffic. Direction: separate scope or instrument after primary baseline. Confidence: high about bypass, low about relevance to current primary workload.

# 8. RATE-LIMIT / PROVIDER-PRESSURE FINDINGS

- Runtime pressure comes primarily from fresh uncached startup probes, configured multi-model/key chains, failover attempts, repair/rescue calls, and repeated browser-induced decisions that are not currently measurable.
- Probes run concurrently. This reduces startup wall-clock time but can create a provider burst; no telemetry currently measures burst size against rate-limit results.
- Rate-limit classification and cooldown behavior already exist: 429/quota failures are classified, per-key/project cooldowns are recorded, retry-after text is parsed when present, and quota guards can park instances.
- Timeouts receive adaptive timeout, sibling/family cooldown, and persistent backoff treatment; these are useful protections but not linked to a normalized transition event.
- Same-model repair is correctly attempted before provider failover for malformed structured output. It should not be removed; the gap is accounting and linkage.
- Vision is demand-driven, and normal vision cache reuse avoids unchanged-screen calls. Ineffective-action recovery bypass is deliberate safety behavior and needs measurement rather than blanket suppression.
- Development/Codex pressure is separate: repeated live diagnostics, parallel live runs against the same providers, and rereading large raw logs can create avoidable external requests and context consumption.
- Do not weaken failover or useful retries. First measure provider/model/purpose, evidence state, cooldown, and outcome relationships.

# 9. CODEX USAGE INEFFICIENCIES

- **CDX-001 — confirmed.** No task-local brief preserves the active path, inspected files, hypotheses, and tests. This causes architecture rediscovery after context compaction/new sessions. Recommendation: git-ignored `.codex/work/<task>/brief.md`.
- **CDX-002 — confirmed.** Logs are large plain text with no deterministic provider-summary parser. Recommendation: parse `MODEL_ATTEMPT_EVENT` and known diagnostic lines once into a compact timeline/summary.
- **CDX-003 — confirmed.** No evidence cache records command, revision, relevant files, result, and invalidation condition. Recommendation: task-local JSON/Markdown evidence index; still rerun final required checks.
- **CDX-004 — workflow risk.** Broad `./scripts/check.sh` is the canonical full deterministic check but is wasteful after every tiny edit. Recommendation: syntax/import → focused test → affected suite → full check at meaningful checkpoints/final.
- **CDX-005 — strongly supported.** Live diagnostics can be rerun when deterministic tests would reproduce the discovered behavior. Recommendation: convert first observation into a fixture/regression and rerun live only for unmocked integration boundaries.
- **CDX-006 — strongly supported.** Raw logs and repeated runtime traces are likely re-ingested instead of compacted. Recommendation: retain compact failure timeline, provider attempts, state transitions, and root-cause candidates; retrieve raw lines only when needed.
- **CDX-007 — workflow risk.** Many small speculative edits/rechecks increase context overhead. Recommendation: rank issues, make one coherent patch for the highest-confidence issue, verify, then reassess.
- **CDX-008 — confirmed opportunity.** Deterministic survey fast paths and bounded prompt sections already reduce calls, but their avoided-call value is not summarized. Recommendation: telemetry should count deterministic decisions and evidence-unchanged calls.

# 10. RECOMMENDED TELEMETRY DESIGN

Add a small runtime-owned telemetry component adjacent to the existing logging owner—prefer `agent_first_browse.telemetry` with `logging.py` providing sink/configuration. Do not create a second orchestration path or put raw telemetry into `BrainState`.

Use a run-scoped context populated after `BrainState.run_id` exists. Pass compact context through the existing invocation callback: run ID, survey attempt ID, browser step ID, snapshot revision/hash, evidence fingerprint, capability, and purpose.

Emit one normalized event per external request, including probes and repairs. Use nullable fields for data unavailable from a provider. Add a separate candidate-selection/skip event only for candidates considered for the current request.

Example:

```json
{
  "event": "provider_attempt",
  "run_id": "brain_123",
  "survey_attempt_id": "survey_7",
  "browser_step_id": "step_42",
  "request_group_id": "req_9",
  "request_id": null,
  "provider": "google",
  "model": "gemini-3.5-flash-lite",
  "model_instance": "gemini-text:gemini-3.5-flash-lite:3",
  "capability": "text",
  "purpose": "worker_decision",
  "attempt_number": 1,
  "repair_number": 0,
  "started_at": "2026-09-15T00:00:00Z",
  "latency_ms": 1504,
  "result": "success",
  "failure_class": null,
  "http_status": null,
  "timeout": false,
  "rate_limited": false,
  "cooldown_active": false,
  "cache_hit": false,
  "capability_probe": false,
  "failover_from": null,
  "failover_to": null,
  "input_tokens": null,
  "output_tokens": null,
  "total_tokens": null,
  "estimated_input_tokens": 1200,
  "health_before": {"p_fail": 0.1, "cooldown": false},
  "health_after": {"p_fail": 0.07, "cooldown": false},
  "evidence_revision": "snap_42",
  "evidence_changed_since_prior_call": true
}
```

Recommended purpose vocabulary: `capability_probe`, `worker_decision`, `vision_diagnosis`, `coordinate_correction`, `planner`, `reality_check`, `consensus_vote`, `content_critic`, `outcome_judge`, `structured_repair`, and `request_size_retry`.

Capture `response_metadata`, `usage_metadata`, provider request IDs, retry-after, and rate-limit headers only when exposed by the SDK/adapter. Cloudflare already puts `result["usage"]` into `AIMessage.response_metadata`; normalize it. Do not turn estimates into actual usage and do not claim cost without explicit pricing configuration.

Redact keys, cookies, passwords, prompts containing private survey data, raw screenshots, and response bodies. Retain only sanitized error diagnostics, hashes, sizes, statuses, and controlled metadata.

Run-level summary should include:

- text, vision, audio, repair, and probe request counts;
- success/failure/timeout/rate-limit/auth/model-not-found counts;
- per provider/model attempts, success, failure classes, latency p50/p95 when meaningful, total latency, known token totals, probe time, repair rate, failovers, cooldown/quota skips;
- total provider wall time;
- unchanged-evidence and intentional cache-bypass indicators;
- deterministic decisions that avoided model calls;
- unknown-token call count.

Write a compact JSON summary plus optional human-readable summary at finalization. Prefer per-run JSONL for events when file logging is enabled, while retaining existing console logs.

# 11. CODEX EFFICIENCY DESIGN

- Start every implementation task by reading the handoff/task brief, then search symbols (`rg`) before reading ranges.
- Record active files, invariants, hypotheses, commands, test results, and next action in a git-ignored task-local brief.
- Cache deterministic evidence by source revision and relevant file set. Invalidate only when relevant inputs change; always rerun required final checks.
- Parse large logs once into a compact failure timeline/provider summary. Keep raw logs out of context except for targeted retrieval.
- Use the test ladder: syntax/import/static check → focused test → affected subsystem → `./scripts/check.sh` at checkpoint/final → live/integration only when explicitly justified.
- Use one live diagnostic run to discover integration behavior, then build a deterministic regression/fixture. Do not parallelize live runs against the same provider unless measuring concurrency.
- Fix one ranked, high-confidence issue per iteration; verify before taking on the next.
- Batch related searches, reads, log aggregation, and mechanical edits.
- Preserve necessary reasoning and tests; optimize repeated evidence, not investigation depth.

# 12. IMPLEMENTATION PRIORITIES

### P0 — Implement first

1. **Run-scoped telemetry context** — addresses TEL-001, TEL-015. Files: new `telemetry.py`, `logging.py`, `agent/graph.py`, failover callback/call sites. Behavior: all events use actual run context and compact browser/survey correlation. Improvement: joinable events and browser/provider separation. Risk: context plumbing errors. Tests: context propagation and run-ID correlation.
2. **Normalized provider-attempt events** — addresses TEL-002, TEL-004, TEL-007, TEL-008. Files: `models/failover.py`, `models/probes.py`, `models/providers.py`, call sites. Behavior: common capability/purpose/result/timing/failure fields. Improvement: reliable per-call accounting. Risk: event contract drift. Tests: success, timeout, 429, HTTP/auth/dead classification.
3. **Repair/failover linkage and repair-success events** — addresses TEL-005, TEL-006, TEL-008, PROV-003. Files: `models/failover.py`, Cloudflare adapter if needed. Behavior: request group, attempt number, repair number, next candidate links. Improvement: accurate repair/failover cost and outcome. Risk: accidentally altering retry order. Tests: same-model repair success/failure before sibling failover.
4. **Health/cooldown/probe-cache event state** — addresses TEL-009, TEL-010, TEL-011. Files: `health.py`, `failover.py`, `probes.py`, routing. Behavior: compact before/after and skip/blocked reasons. Improvement: explains avoided calls and rate-limit handling. Risk: exposing too much state or changing scheduling. Tests: cooldown, quota guard, hard-dead, schema blacklist, cache hit, circuit open.
5. **Nullable provider metadata extraction** — addresses TEL-012, TEL-013. Files: `failover.py`, `providers.py`. Behavior: capture SDK usage/request/rate metadata when present; estimates remain separate. Improvement: actual token/rate-limit visibility. Risk: provider-specific metadata assumptions. Tests: metadata present/absent and redaction.
6. **Run summary accumulator/output** — addresses TEL-016, TEL-017. Files: telemetry module, `logging.py`, `agent/graph.py`. Behavior: concise summary at finalization. Improvement: no manual log reconstruction. Risk: summary state leaks or finalization failure. Tests: aggregation and partial/failure finalization.
7. **Deterministic log parser** — addresses CDX-002, TEL-016. Files: `scripts/diagnostics/`. Behavior: parse events/probe lines into compact summaries without secrets. Improvement: lower context and repeated-log usage. Risk: parser silently drops malformed records. Tests: fixture logs and malformed-line reporting.

### P1 — Implement next

1. **Candidate selection/skip events** — addresses TEL-003, PROV-002, PROV-007. Files: `routing.py`, `failover.py`, `probes.py`, `health.py`. Behavior: record bounded candidate decisions/reasons. Improvement: identify dead/cooldown/quota/probe waste. Risk: logging volume. Tests: each skip reason and no scheduling change.
2. **Explicit purpose at all shared call sites** — addresses TEL-002, PROV-005. Files: worker/cognition/verification callers. Behavior: classify worker, planner, vision, correction, judge, and auxiliary calls. Improvement: provider workload attribution. Risk: mislabeled calls. Tests: purpose propagation contract.
3. **Evidence fingerprint correlation** — addresses TEL-015, TEL-017, PROV-004, PROV-006. Files: `agent/state.py`, `agent/graph.py`, `workers/decision.py`, `perception/vision.py`. Behavior: record unchanged evidence and cache-bypass reason; do not suppress calls yet. Improvement: measure browser-induced duplicate inference. Risk: privacy/hash instability. Tests: same/different snapshot and intentional vision recovery.
4. **Deterministic fixture/regression harness** — addresses CDX-005, PROV-004. Files: `tests/unit`, `tests/regression`, shared fakes. Behavior: replay provider failures, malformed output, stale browser evidence, SPA changes, and recovery. Improvement: fewer live runs and provider calls. Risk: unrealistic fixtures. Tests: staged fake provider/browser scenarios.
5. **Task-local brief/evidence-cache workflow** — addresses CDX-001, CDX-003, CDX-004, CDX-006, CDX-007. Files: git-ignored `.codex` tooling/docs or repository contributor guidance. Behavior: preserve findings and invalidate checks by source change. Improvement: less repeated Codex discovery/checking. Risk: stale evidence if invalidation is weak. Tests: deterministic artifact format/parser checks.
6. **Measure probe burst and redundant concurrency before policy changes** — addresses PROV-001 and rate-pressure findings. Files: telemetry summary/diagnostic first; only then registry/probe policy if evidence warrants. Improvement: evidence-based startup optimization. Risk: premature lazy-probe behavior change. Tests: probe count/cache/order invariants.

### P2 — Optional/future

1. **Promotion telemetry boundary** — addresses TEL-018, PROV-008. Files: promotion supervisor/planner. Separate or instrument its clients after primary baseline. Risk: separate architecture/evaluation scope.
2. **Configured pricing/cost reporting** — addresses TEL-014. Only when pricing is explicit/versioned. Risk: stale pricing and false precision.
3. **External telemetry export/concurrency dashboards** — addresses long-term observability/rate-pressure analysis. Avoid new operational dependencies until local JSONL baseline is useful.

# 13. REQUIRED REGRESSION TESTS

- `test_provider_attempt_event_uses_brain_run_id` — TEL-001.
- `test_provider_event_contains_capability_and_purpose` — TEL-002.
- Successful text, vision, audio, and capability-probe event tests — TEL-002/TEL-004.
- Timeout, 429/rate-limit, quota, transport, schema, authentication, and model-not-found classification tests — TEL-007/TEL-009.
- Same-model malformed-output repair emits linked failure and repair-success/failure events before sibling failover — TEL-005/TEL-006/PROV-003.
- Request-size retry and JSON-mode schema rescue have distinct repair/retry numbers — TEL-008.
- Health-before/after, cooldown, quota guard, timeout backoff, hard-dead, and circuit-open event tests — TEL-009/TEL-011.
- Probe cache hit, hard-dead skip, representative selection, and lazy vision probe tests — TEL-010/PROV-001/PROV-002.
- Provider response metadata present/absent, request ID, usage, retry-after, and rate-limit header extraction tests — TEL-012/TEL-013.
- Secret redaction tests for diagnostics, event fields, and parser output — TEL-012/TEL-013.
- Run-summary aggregation tests for counts, latency, failures, repairs, failovers, probes, cooldown skips, known/unknown tokens, and unchanged evidence — TEL-016/TEL-017.
- Parser fixture tests for valid event lines, probe prose, malformed JSON, truncation, and no secret leakage — CDX-002.
- Same/different browser evidence fingerprint tests and intentional ineffective-recovery vision cache bypass — TEL-015/TEL-017/PROV-004/PROV-006.
- Purpose propagation tests for worker, planner, reality, consensus, critic, outcome judge, vision diagnosis, and coordinate correction — TEL-002/PROV-005.
- Characterization tests proving provider ordering, bounded attempts, cooldown behavior, lazy vision, deterministic fast paths, Overwatch flow, and same-model repair are unchanged — architectural invariants.
- Evidence-cache/task-brief format and invalidation tests if tooling is implemented — CDX-001/CDX-003.

# 14. ARCHITECTURAL INVARIANTS

- Canonical runtime is under `src/agent_first_browse`; do not recreate root or retired orchestration implementations.
- `BrainState` is the orchestration source of truth with single-writer discipline.
- Workers and cognition propose/evaluate; they do not execute browser effects.
- Overwatch verifies proposals, commits trusted outcomes, and owns idempotency, retry, rollback, and completion semantics.
- DOM/accessibility evidence is default; vision is an ambiguity/recovery escalation and must remain bounded.
- Preserve configured provider/model ordering, bounded retry/failover budgets, adaptive timeout, health, cooldown, quota, and circuit-breaker semantics.
- Malformed structured output is repaired on the same model before provider/model failover.
- Probe cache, hard-dead pruning, lazy vision, and deterministic survey fast paths must not be weakened without measurement.
- Do not convert ordinary provider/model/retry/liveness exhaustion into autonomous continuous-survey finalization.
- Preserve intent-journal and stale/duplicate-action protections.
- Never log API keys, cookies, passwords, complete sensitive prompts, raw screenshots, or private survey data.
- Ordinary validation remains deterministic, credential-free, network-free, browser-free, and provider-free.
- Structural or telemetry work must not increase model/provider call fan-out or change action semantics.

# 15. UNRESOLVED QUESTIONS

- Which exact usage/request metadata fields are returned by each installed LangChain/provider version? Matters for TEL-012/TEL-013; check adapter/SDK response objects with deterministic fakes or documented local APIs. Does not block event schema if fields remain nullable.
- Should probe events and ordinary attempts share one JSONL sink or use separate event types in the same sink? Matters for parser design; does not block P0.
- Is promotion provider traffic in the operational scope of the requested summary? Matters for TEL-018; does not block primary P0/P1.
- What is the acceptable telemetry retention/rotation policy for long continuous runs? Matters for file volume/privacy; does not block in-memory summary or bounded JSONL implementation.
- Which browser state is the canonical `browser_step_id` across LangGraph node retries? Matters for TEL-015; inspect active state update boundaries before implementing, but use snapshot revision/fingerprint as a safe interim correlation. This may affect P1 detail, not P0 event normalization.

# 16. IMPLEMENTATION START POINT

Begin with `models/failover.py`, `models/probes.py`, `models/health.py`, `agent/graph.py`, `logging.py`, and the existing model/vision tests. Do not repeat the architecture audit: the active path and invariants above are established. First add tests for a run-scoped event context, successful/failed attempts, repair linkage, and nullable metadata; then implement the P0 event emitter and summary accumulator without changing routing. Next add candidate skip reasons and explicit purpose/context at call sites, followed by evidence fingerprints and deterministic log/fixture tooling. Revalidate only the claims marked unresolved or conditional; preserve existing provider ordering, lazy vision, cooldowns, bounded failover, same-model repair, and Overwatch behavior.
