# Architecture

This document describes the current Agent First Browse runtime. Structural
package migration is complete; future changes preserve these ownership
boundaries and invariants rather than recreating historical architectures.

## Product identity

- Distribution: `agent-first-browse`
- Import package: `agent_first_browse`
- CLI: `agent-browse`

## Runtime path

```
agent.sh / Start-Agent.ps1 / agent-browse
    -> agent_first_browse.cli
    -> agent_first_browse.agent.graph.run_brain
    -> LangGraph nodes and workers
    -> verification.Overwatch
    -> actions and browser runtime
    -> fresh perception and state update
```

## Ownership

### Agent, state, and persistence

`agent_first_browse.agent.graph` owns graph construction, node orchestration,
bounded per-attempt recovery, continuous-session continuation, and completion
handling.
`agent_first_browse.agent.state` owns typed orchestration state.
`agent_first_browse.persistence` owns checkpoint retention and state
persistence.

### Workers

`agent_first_browse.workers` owns worker contracts, prompt construction,
deterministic paths, model-backed decisions, escalation, and the worker
façade. Workers propose one grounded action at a time; they do not execute
browser effects.

### Models

The public model subsystem is `agent_first_browse.models`:

- `schemas.py` — model contracts, including `ModelClient`;
- `providers.py` — provider adapters and client/pipeline construction;
- `health.py` — health, cooldown, quota, probe freshness, and persistence;
- `routing.py` — deterministic role/tier selection and ordering;
- `probes.py` — startup capability probing and pruning;
- `failover.py` — ordinary invocation, budgets, retry/failover, and recovery;
- `registry.py` — stable public façade and coordination.

The structured-output invariant is:

```
malformed structured output
    -> same-model repair when supported
    -> provider/model failover only if repair fails
```

Provider ordering, model-call count, retry budgets, timeouts, health state, and
cooldown semantics are part of this subsystem's behavior.

### Perception, browser, actions

`agent_first_browse.perception` owns DOM, accessibility, diff, engine, and
vision evidence. `agent_first_browse.browser` owns browser launch/session
lifecycle, CDP and Playwright integration, stealth, warm-up, input, overlays,
platform helpers, and site customization. `agent_first_browse.actions` owns
the browser-action façade. Warm-up and stealth are shared browser concerns;
promotion consumes them and does not own them.

### Verification and cognition

`agent_first_browse.verification` owns action feedback and safety, action and
outcome verification, progress criticism, and Overwatch. Overwatch is the final
action commit authority and protects intent-journal, idempotency, verification,
retry, rollback, and completion semantics.

`agent_first_browse.cognition` owns deterministic locks/clarity/stagnation
and model-backed reasoning, consensus, reality reconciliation, PRM, WebDreamer,
and content critique. Cognition proposes or evaluates; it does not execute
browser actions.

### Domain packages and infrastructure

`agent_first_browse.survey` owns survey context, profiles, recipes, audio,
outcomes, quirks, benchmarks, and package data. `agent_first_browse.memory`
owns campaign, skill, intent-journal, and content memory. Shared logging is
owned by `agent_first_browse.logging`. `agent_first_browse.promotion`
owns the separate promotion/browser-promoter graph, state, integrations,
database, and promotion-only observability.

### Survey liveness

`agent_first_browse.survey.liveness` owns the monotonic survey-attempt and
run-level liveness policy. Typed controller state is carried by `BrainState`;
the graph consumes decision, recovery, rollback, model, and wall-clock budgets
per attempt. Only Overwatch-verified logical transitions or terminal survey
evidence reset attempt budgets. Repeated actions/layouts first drive a bounded
change of tactic through retry, visual diagnosis, recovery, and rollback;
verified progress can never be reclassified as a state cycle. Fresh perception
after a navigation runs before stale dwell-time evaluation, so a newly loaded
question is observed before any boundary decision. Wall-clock breakers also
respect the minimum deliberation-cycle floor. Exhausting a cheap DOM-settling
hold exposes the state to model/vision recovery rather than authorizing survey
abandonment. Attempt exhaustion converges on
`SURVEY_ATTEMPT_EXHAUSTED`, after which the only permitted proposal is the
guarded `abandon_survey` return to a known provider boundary. Overwatch
independently rejects stale, abandoned, or exhausted-attempt proposals. Failed
offer identities are grounded from the current selector snapshot and bound to
the existing dashboard attempt before Overwatch dispatches the click. A
verified no-effect selection quarantines that provider-scoped fingerprint
immediately, so the next perception can select another eligible card without
leaving the dashboard; a verified entry preserves the same attempt identity.
Dashboard stall accounting counts failed grounded offer actions, not passive
perception turns. A successful click with verified DOM change remains eligible
and is labelled as entry settling until fresh perception proves survey entry.
Blank external pages require repeated observations and a wall-clock load grace
before they can be labelled `load_failed`.
Failed identities remain suppressed for the remainder of the run. In
continuous mode, run-level limits are rolling anti-hot-loop windows:
when one trips, counters reset for a fresh window, failed-offer history and
completion accounting remain, and the session continues rather than finalizing.
Provider authentication is an entry boundary, not a survey recovery tactic:
an observed login form rotates to a differently hosted configured provider. A
continuous run must not turn ordinary liveness, model, provider, or retry
exhaustion into autonomous finalization; explicit cancellation is the normal
stop mechanism. An unrecoverable safety boundary may still stop effects rather
than inventing a browser state. Provider outcome learning must not treat
historical abandonment as success: until a provider has a verified completion,
startup follows configured order and failure rotation excludes the current
provider. A provider that repeatedly fails before entering a survey is scored
below a provider with verified entry or screen-out evidence; dashboard failure
and survey-stage outcomes are separate signals. Explicit user instructions
naming a configured provider by brand, such as “SurveyStreak”, take precedence
over learned ranking. Survey vision may use one bounded correction-level coordinate
validation after its primary visual consult; that safety check must not consume
the only primary vision budget and abandon the survey before dispatch. If the
secondary check is unavailable because of timeout, throttling, or model-budget
exhaustion, a high-confidence screenshot coordinate remains an explicit
deferred-validation action. Overwatch bounds the coordinate and commits the
click; only an explicit visual mismatch discards it.
Authentication walls are recorded as run-scoped normalized provider-host
failures in BrainState. All previously rejected providers are excluded from
rotation, and once the configured provider set is exhausted the run enters an
actionable authentication boundary instead of bouncing between login pages.
A standalone dashboard sign-in link is not sufficient evidence of an
authentication wall: an actual credential form/auth route is required, and
fresh survey runs do not inherit cognitive steering from prior runs. Provider
outcome history, SkillMemory workflows, and survey recipe replay are disabled
for continuous runs by default and require the explicit
`SURVEY_PERSISTED_COGNITION_ENABLED=true` opt-in. `BrainState.history`, failed
offer/liveness state, and intent-journal protection remain run-local bounded
control state. Campaign logs, checkpoints, and model-health telemetry are
durable diagnostics/infrastructure; they are not prompt memory and must not
silently bias a new run. `actions.tools.set_page()` also clears page-scoped
selector, crash, and discovery caches when a browser run starts.
grounded visible survey offers take precedence over an ambiguous login-link
signal.
The default provider pool intentionally excludes Qmee; Qmee-specific recovery
helpers remain compatibility code for explicit legacy configurations only.

## Promotion boundary

Promotion is a separate domain graph. It uses canonical browser helpers and
the model registry where that is already an established contract, but its
promotion-specific inference paths remain isolated:

- `promotion/browser_promoter/worker_planner.py` invokes registry-provided
  clients with promotion-specific prompts, structured parsing, and retry
  behavior for reasoning and vision agents;
- `promotion/browser_promoter/supervisor_subgraph.py` constructs its own
  `ChatOpenAI` instances and invokes its supervisor chain;
- promotion graph `.ainvoke()` calls execute the promotion graph, not the
  primary browser-agent graph.

These paths are not imported by the primary runtime. Unifying them would be a
behavioral inference change and is deferred until it has its own evaluation.

## Dependency direction

```
cli -> agent graph/state
          |       \\
          v        v
       workers  cognition/models/domain
          |        |
          +--> proposal
                    |
                    v
           verification / Overwatch
                    |
                    v
             actions / browser
                    |
                    v
              perception -> state
```

Canonical core packages must not import root modules, retired namespaces,
`app.*`, `python-orchestrator`, the historical runtime `skills` package,
or promotion internals for shared functionality. Intentional compatibility
surfaces point inward to canonical packages.

## Invariants

- BrainState remains the orchestration source of truth with single-writer
  discipline.
- Workers propose actions; Overwatch verifies and commits them; actions/browser
  modules perform effects; fresh perception records outcomes.
- DOM/accessibility evidence is the default; vision is an ambiguity escalation.
- Verified progress is sticky and individual attempt recovery loops remain
  bounded; continuous sessions reopen rolling run windows after guard trips.
- Continuous survey sessions are indefinite by default and continue through
  provider rotation, attempt abandonment, model/provider recovery, and rolling
  liveness windows until explicit user cancellation or an unrecoverable safety
  boundary.
- Cognitive reset is a deliberate boundary: durable audit data is retained,
  while stale learned workflows and provider preferences are excluded from a
  fresh continuous run unless explicitly enabled and evaluated.
- Intent-journal and duplicate-action protection remain around uncertain effects.
- Same-model structured repair precedes unnecessary sibling/provider failover.
- Structural changes do not increase model/provider call fan-out or weaken safety.

## Validation and layout

The canonical local and CI command is `./scripts/check.sh`. It runs Ruff,
shell syntax validation, repository naming/architecture checks, and the
credential-free unit/regression suite. Browser, provider, network, and
credentialed checks are opt-in under `tests/integration`, `tests/live`, and
`scripts/smoke`.

`pyproject.toml` is the packaging source of truth; source discovery is rooted
at `src/`, and the installed entry point is
`agent-browse = agent_first_browse.cli:main`.

```
src/agent_first_browse/  canonical runtime
tests/unit/              deterministic isolated tests
tests/regression/        deterministic invariants
tests/integration/       local multi-module or browser-boundary tests
tests/live/              explicit provider/browser/network tests
scripts/                 validation, diagnostics, manual, and smoke tools
docs/                    development, audits, plans, and decisions
examples/                example objectives, prompts, and configuration
```

The repository root contains project metadata, canonical documentation,
supported shell/PowerShell launchers, and external-tool files only. No second
application package or retired orchestration tree is supported.
