# Agent First Browse development rules

Structural package migration is complete. Preserve canonical ownership and
focus current work on deterministic validation, measurement, and evaluation.
Do not recreate root implementations or historical orchestration trees.

## Canonical runtime

```
agent.sh / Start-Agent.ps1 / agent-browse
  -> agent_first_browse.cli
  -> agent_first_browse.agent.graph.run_brain(...)
  -> workers and cognition
  -> models and failover
  -> verification.Overwatch
  -> actions/browser/perception
```

The import package is `agent_first_browse`; the distribution is
`agent-first-browse`; the installed CLI is `agent-browse`.

## Current priorities

1. Preserve canonical package ownership and dependency direction.
2. Keep ordinary validation deterministic and credential-free.
3. Measure behavior before optimizing it.
4. Establish telemetry and evaluation baselines before behavioral changes.
5. Preserve Overwatch as the action commit/execution authority.
6. Preserve model provider ordering, bounded failover, and same-model
   structured-output repair before failover.
7. Preserve continuous-survey autonomy: a continuous survey run remains alive
   until explicit user cancellation, while exhausted attempts rotate/recover
   through fresh verified provider boundaries.

Telemetry, inference-cost optimization, worker-contract redesign, capability
routing, prompt reduction, and subagents are separate future work.

## Non-negotiable runtime invariants

- Workers propose one grounded browser action; they do not execute effects.
- Overwatch verifies proposals, commits trusted outcomes, and protects
  idempotency, retry, rollback, and completion semantics.
- BrainState is the orchestration source of truth with single-writer discipline.
- DOM/accessibility evidence is the default; vision is an ambiguity escalation.
- Verified progress is sticky and each individual recovery/attempt loop is
  bounded. In continuous survey mode, exhausted attempt budgets are recovery
  signals, not permission to finalize the entire run; run-level guards reopen
  rolling work windows and preserve failed-offer history.
- A repeated layout or action is first evidence to change tactic, not evidence
  that the survey is incompletable. Never classify Overwatch-verified progress
  as a state cycle. Permit fresh perception after navigation before applying a
  stale dwell timeout, and require multiple bounded recovery/rollback tactics
  before liveness may authorize `abandon_survey`.
- Exhausting the cheap native-control/DOM-settling hold escalates to fresh
  model and visual diagnosis. It does not label the survey incompletable or
  authorize a provider return.
- Continuous survey mode is indefinite by default. Do not add autonomous
  finalization for ordinary model, provider, retry, timeout, or liveness
  exhaustion. Only explicit cancellation or an unrecoverable safety boundary
  may end the continuous run.
- Ground dashboard offers from the current selector snapshot and bind their
  provider-scoped fingerprint before execution. A verified no-effect selection
  is quarantined before the next decision; do not restart the same inert card
  or create a second attempt when a pre-bound offer successfully opens.
- Merely seeing offers on repeated dashboard snapshots is not a dashboard
  stall. Count grounded offer actions that actually had no effect. A verified
  DOM change after an offer click is `offer_selection_progress_pending` while
  entry settles, not a failed or incompletable offer.
- Provider learning must not promote a provider based only on repeated
  abandonment or reward a provider that repeatedly fails before survey entry.
  Verified entry/screen-out evidence is a distinct signal from dashboard
  failure. Until there is useful outcome evidence, preserve configured startup
  order and use outcome-aware rotation after authentication or liveness
  failure. An explicit user instruction naming a provider by brand (for example
  “SurveyStreak”) takes precedence over learned provider ranking. Coordinate
  safety validation after a primary vision consult is a bounded correction
  check, not a reason to exhaust the survey before acting. An explicit visual
  mismatch rejects the coordinate; validator timeout, throttling, or model
  budget exhaustion preserves a high-confidence target for Overwatch's bounded
  coordinate execution so the intended click is not silently converted into a
  wait or abandoned survey.
- Authentication walls are run-scoped provider failures. Record the normalized
  provider host in BrainState, exclude every provider already rejected for
  authentication, and stop with an actionable authentication boundary after
  the configured provider set has been exhausted. Never bounce between two
  already-rejected login pages indefinitely.
- A dashboard’s standalone “Sign in” link is not an authentication wall when
  grounded survey offers are visible. Require an actual credential form/auth
  route, and let offer perception override ambiguous login-link signals.
- Every new browser run starts with fresh cognitive steering. In continuous
  survey mode, prior-run SkillMemory, recipe replay, and provider outcome
  history are ignored by default; opt into them only with
  `SURVEY_PERSISTED_COGNITION_ENABLED=true` after evaluation. Current-run
  history and liveness state remain bounded and active. Audit logs, campaign
  telemetry, checkpoints, and model-health data may persist for diagnosis but
  must not silently steer a fresh survey run.
- Intent-journal protection remains around uncertain side effects.
- Model failover preserves provider/model order, retry budgets, timeouts, health,
  cooldowns, and call count.
- Malformed structured output is repaired on the same model when supported;
  provider/model failover happens only after repair failure.

## Package boundaries

Application code belongs under `src/agent_first_browse/`:

- graph/state/persistence under `agent` and `persistence`;
- models under `models`;
- workers under `workers`;
- verification/cognition under their named packages;
- browser mechanics and shared warm-up/stealth under `browser`;
- browser actions under `actions`;
- perception, memory, survey, and promotion under their named packages.

Canonical packages must not import root modules, `app.*`,
`python-orchestrator`, the retired runtime `skills` package, or promotion
internals for shared functionality. Compatibility surfaces, if intentionally
retained, point inward to canonical code.

## Testing and validation

Tests are separated into `tests/unit/`, `tests/regression/`,
`tests/integration/`, and `tests/live/`. Ordinary pytest and
`./scripts/check.sh` must not require credentials, network access, a browser,
or provider services. Browser/provider/manual scripts are opt-in under
`scripts/smoke/` and related tool directories.

Use the cheapest sufficient deterministic checks first:

```
focused unit/regression test
  -> affected subsystem suite
  -> ./scripts/check.sh
  -> live/integration checks only when explicitly justified
```

Never weaken an invariant to make a test pass. Record pre-existing failures
separately from regressions.

## Safe changes

Read `ARCHITECTURE.md` and inspect active callers before changing ownership,
state, side effects, prompts, retries, browser behavior, or persistence.
Preserve public contracts and defaults. Do not mix behavior changes with
unrelated cleanup.

Use standard library or existing dependencies for tooling. Do not add
production dependencies without a concrete need. Keep documentation truthful
about the current runtime.

## Branch workflow

Use `development` for ongoing work and as the base for feature branches.
Target `development` for feature reviews and `main` for releases from
`development`. Keep `base_refac` as a historical reference. Check the active
branch before editing and report a mismatch without switching automatically.

## Git safety

Preserve user work. Before editing, inspect `git status --short` and do not
overwrite unrelated changes. Never use destructive reset, clean, checkout, or
history-rewrite commands unless explicitly requested. Do not switch branches,
commit, tag, merge, or push unless explicitly requested.

## Development skills

Repository development skills live under `.agents/skills/`. They are not
application runtime actions. Use repository-owned checks and do not invoke live
providers, browsers, websites, or credentials for source-only changes.
