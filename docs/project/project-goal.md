# Project Goal: Measurable, Safe Browser Automation

Agent First Browse should complete legitimate browser tasks safely and
reliably. It should ground each action in current page evidence, execute one
proposal at a time, and verify the resulting state. Continuous survey sessions
must keep recovering, rotating providers, and trying eligible work until the
user explicitly cancels them; they must not abandon the whole run merely
because one attempt or rolling liveness window failed.

Ordinary one-task objectives may still finish after verified success or a
bounded useful diagnosis. Continuous mode has a different terminal contract:
there is no autonomous “give up” state for ordinary struggle.

## Current runtime commitments

- Accessibility and DOM evidence remain the default perception path.
- Vision is used for genuine visual ambiguity, custom controls, and other
  evidence gaps.
- Workers propose actions; Overwatch remains the verification and commit
  authority.
- Intent journaling and idempotency protection prevent uncertain effects from
  becoming duplicate actions.
- Malformed structured output is repaired on the same model when supported;
  provider/model failover occurs only after repair fails.
- CAPTCHA handling retains independent read/compare checks and is not collapsed
  into generic retry suppression.
- Provider ordering, health/cooldown state, retry budgets, and model-call
  behavior remain explicit and bounded per action/attempt. Run-level limits in
  continuous mode are rolling recovery windows, not terminal session limits.

## Continuous autonomy contract

- A continuous survey run is indefinite by default and ends only on explicit
  user cancellation or an unrecoverable safety boundary.
- Attempt-level liveness remains bounded so one survey cannot loop forever.
  Repetition must first trigger several distinct bounded recovery tactics.
  Exhaustion may return through Overwatch only after those options are spent,
  quarantine the correct failed offer, and select another offer or provider.
- A bounded DOM-settling hold is one tactic, not an incompletable-survey label.
  When it fails, expose the current state to fresh model/vision diagnosis.
- Overwatch-verified progress is authoritative and cannot be relabelled as a
  state cycle because a provider reuses or alternates page templates. A fresh
  page after navigation must be perceived before stale timeout state is applied.
- Run-level provider-return, model-call, elapsed-time, and consecutive-failure
  guards reopen a fresh accounting window after logging diagnostics. They must
  preserve failed-offer history and must not route the whole run to finalize.
- Rolling windows are not permission to replay uncertain side effects. Intent
  journaling, stale-snapshot rejection, idempotency, and trusted-boundary
  verification remain mandatory.
- Dashboard offer selection is an explicit attempt substage. The offer's
  provider-scoped fingerprint is bound from current selector evidence before
  execution; a verified no-effect click is quarantined immediately so another
  eligible card or provider can be selected without restarting the same card.
  Passive dashboard observations are not failures; a verified DOM-changing
  offer click remains in an entry-settling state until new evidence arrives.
- Historical abandonment alone must not make a provider the startup default.
  Configured order remains authoritative until verified completion evidence
  exists, and authentication/liveness failures must rotate away from the
  current provider. A required coordinate-validation consult is accounted as a
  bounded correction check so the first real survey question can still be
  attempted.
- Qmee is not part of the default or local configured provider pool. Its
  compatibility helpers may remain for explicitly supplied legacy URLs, but
  autonomous provider selection must not introduce it.
- Provider learning must distinguish dashboard/entry failure from verified
  survey entry, screen-out, and completion. A provider that cannot get into a
  survey must not be heavily weighted merely because another provider has
  completion history. A direct user instruction naming a configured provider
  by brand, such as SurveyStreak, overrides learned ranking for initial
  navigation.
- Authentication failures are quarantined for the current run by normalized
  provider host. Rotation must exclude every quarantined provider and end in a
  clear authentication boundary once all configured providers are unavailable;
  it must never alternate indefinitely between rejected login pages.
- Do not classify a public dashboard’s standalone “Sign in” link as a blocked
  provider when current selector evidence contains usable survey offers.
- Cancellation is an external control signal. Do not implement ordinary
  autonomous finalization as a substitute for cancellation.

## Cognitive reset and durable telemetry

Every browser run must begin with malleable decision-making. In continuous
survey mode, prior-run provider outcomes, SkillMemory workflows, and exact-page
recipe replay are ignored by default because stale browser assumptions can
create provider loops or immediate abandonment. Set
`SURVEY_PERSISTED_COGNITION_ENABLED=true` only as an explicit evaluated
experiment. Current-run verified history and liveness controls remain active
and bounded. Logs, checkpoints, campaign records, and model-health caches are
retained as audit/infrastructure data, but are not permission to steer the next
run or replace fresh page evidence.

## Future goals

### Telemetry and evaluation

Add structured, credential-redacted records for provider attempts, browser
actions, verification outcomes, retries, latency, and terminal causes. Establish
deterministic mock-provider and mock-browser evaluations before changing runtime
policy.

Measure:

- successful task rate and grounded-control accuracy;
- first-model success, failover, and same-model repair rates;
- p50/p95 inference and browser latency;
- model and vision calls per successful task;
- duplicate actions, verification ambiguity, CAPTCHA outcomes, and stop causes.

### Measured cost and reliability reduction

Use evaluation evidence to reduce unnecessary model, vision, retry, and startup
work without weakening safety or verification. Any cost change must preserve
provider ordering, bounded budgets, structured repair ordering, and action
semantics.

### Worker capability architecture

Define explicit worker capabilities, supported action types, modality needs,
risk/cost classes, and model requirements. Introduce this only after the
current worker behavior has a measured baseline; do not infer capability
routing from provider identity alone.

### Selective subagents

Evaluate narrowly scoped subagents only where they reduce genuine uncertainty
or improve bounded recovery. They must use the existing proposal,
verification, and execution boundaries rather than creating a second runtime
orchestration path.

## Safety constraints

- Never weaken domain, action, CAPTCHA, or completion checks for throughput.
- Never log API keys, cookies, passwords, full screenshots, or personal survey
  answers outside an explicitly secured local diagnostic run.
- Never invent or persist respondent identity facts; use configured,
  user-authorized profile data only.
- Keep each action and survey attempt bounded by state, evidence, and
  action-specific budgets. Continuous run continuation is intentionally
  unbounded, but must move through verified boundaries and rolling recovery
  windows rather than repeating an identical action indefinitely.
