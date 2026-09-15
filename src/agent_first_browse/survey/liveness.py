"""Authoritative monotonic liveness policy for survey automation.

The controller is deliberately pure: callers pass the BrainState-owned models
in and persist the returned copies. Browser text can contribute only to the
logical fingerprint; it cannot declare progress or reset a budget.

Attempt budgets are hard and bounded. Continuous-session run guards are
rolling windows: the graph may reopen them after recording a diagnostic while
retaining failed-offer history and completion accounting.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field


class ExhaustionReason(StrEnum):
    IDENTICAL_ACTION_LOOP = "IDENTICAL_ACTION_LOOP"
    NO_PROGRESS_BUDGET = "NO_PROGRESS_BUDGET"
    STATE_DWELL_EXHAUSTED = "STATE_DWELL_EXHAUSTED"
    STATE_CYCLE = "STATE_CYCLE"
    RECOVERY_EXHAUSTED = "RECOVERY_EXHAUSTED"
    ROLLBACK_EXHAUSTED = "ROLLBACK_EXHAUSTED"
    MODEL_BUDGET_EXHAUSTED = "MODEL_BUDGET_EXHAUSTED"
    VERIFICATION_LOOP = "VERIFICATION_LOOP"
    HARD_LIVENESS_BREAKER = "HARD_LIVENESS_BREAKER"
    RUN_LIVENESS_EXHAUSTED = "RUN_LIVENESS_EXHAUSTED"
    PROVIDER_AUTHENTICATION_REQUIRED = "PROVIDER_AUTHENTICATION_REQUIRED"


def _int_env(name: str, default: int, minimum: int = 1) -> int:
    try:
        return max(minimum, int(os.getenv(name, str(default))))
    except (TypeError, ValueError):
        return default


def _float_env(name: str, default: float, minimum: float = 0.1) -> float:
    try:
        return max(minimum, float(os.getenv(name, str(default))))
    except (TypeError, ValueError):
        return default


class SurveyLivenessConfig(BaseModel):
    max_no_progress_cycles: int = 6
    max_state_dwell_seconds: float = 60.0
    max_text_calls_per_state: int = 2
    max_correction_calls_per_state: int = 2
    max_vision_calls_per_state: int = 2
    max_model_calls_per_state: int = 6
    max_model_calls_before_progress: int = 6
    max_recoveries_without_progress: int = 2
    max_rollbacks_without_progress: int = 3
    min_cycles_before_loop_exhaustion: int = 4
    hard_max_cycles_without_progress: int = 8
    hard_max_seconds_without_progress: float = 90.0
    max_consecutive_exhausted_surveys: int = 3
    max_provider_returns: int = 6
    max_run_model_calls_without_completion: int = 24
    max_run_seconds_without_completion: float = 900.0
    state_history_limit: int = 12
    outcome_history_limit: int = 12

    @classmethod
    def from_env(cls) -> SurveyLivenessConfig:
        return cls(
            max_no_progress_cycles=_int_env("SURVEY_MAX_NO_PROGRESS_CYCLES", 6),
            max_state_dwell_seconds=_float_env("SURVEY_MAX_STATE_DWELL_SECONDS", 60.0),
            max_text_calls_per_state=_int_env("SURVEY_MAX_TEXT_CALLS_PER_STATE", 2),
            max_correction_calls_per_state=_int_env("SURVEY_MAX_CORRECTION_CALLS_PER_STATE", 2),
            max_vision_calls_per_state=_int_env("SURVEY_MAX_VISION_CALLS_PER_STATE", 2),
            max_model_calls_per_state=_int_env("SURVEY_MAX_MODEL_CALLS_PER_STATE", 6),
            max_model_calls_before_progress=_int_env("SURVEY_MAX_ENTRY_MODEL_CALLS", 6),
            max_recoveries_without_progress=_int_env("SURVEY_MAX_RECOVERIES_WITHOUT_PROGRESS", 2),
            max_rollbacks_without_progress=_int_env("SURVEY_MAX_ROLLBACKS_WITHOUT_PROGRESS", 3),
            min_cycles_before_loop_exhaustion=_int_env(
                "SURVEY_MIN_CYCLES_BEFORE_LOOP_EXHAUSTION", 4
            ),
            hard_max_cycles_without_progress=_int_env("SURVEY_HARD_MAX_NO_PROGRESS_CYCLES", 8),
            hard_max_seconds_without_progress=_float_env("SURVEY_HARD_MAX_NO_PROGRESS_SECONDS", 90.0),
            max_consecutive_exhausted_surveys=_int_env("SURVEY_RUN_MAX_CONSECUTIVE_EXHAUSTED", 3),
            max_provider_returns=_int_env("SURVEY_RUN_MAX_PROVIDER_RETURNS", 6),
            max_run_model_calls_without_completion=_int_env("SURVEY_RUN_MAX_MODEL_CALLS", 24),
            max_run_seconds_without_completion=_float_env("SURVEY_RUN_MAX_SECONDS_WITHOUT_COMPLETION", 900.0),
        )


class FailedSurveyOffer(BaseModel):
    provider: str
    offer_fingerprint: str
    survey_url_or_offer_identity: str = ""
    failure_reason: str
    failed_at: float


class SurveyRunLivenessState(BaseModel):
    run_id: str = ""
    started_at: float = 0.0
    last_completion_at: float = 0.0
    attempts_started: int = 0
    attempted_survey_fingerprints: list[str] = Field(default_factory=list)
    failed_offers: list[FailedSurveyOffer] = Field(default_factory=list)
    consecutive_exhausted_surveys: int = 0
    provider_return_count: int = 0
    total_model_calls_without_completion: int = 0
    exhausted: bool = False
    exhaustion_reason: ExhaustionReason | None = None


class SurveyLivenessState(BaseModel):
    survey_attempt_id: str = ""
    provider: str = ""
    survey_offer_id: str = ""
    logical_state_id: str = ""
    snapshot_revision: str = ""
    last_verified_progress_step: int = 0
    last_verified_progress_at: float = 0.0
    no_progress_cycles: int = 0
    same_state_cycles: int = 0
    text_calls_since_progress: int = 0
    correction_calls_since_progress: int = 0
    vision_calls_since_progress: int = 0
    total_model_calls_since_progress: int = 0
    verified_progress_observed: bool = False
    recovery_attempts_since_progress: int = 0
    rollbacks_since_progress: int = 0
    held_action_signatures: dict[str, int] = Field(default_factory=dict)
    state_history: list[str] = Field(default_factory=list)
    outcome_history: list[str] = Field(default_factory=list)
    tactic_index: int = 0
    attempt_started_at: float = 0.0
    state_entered_at: float = 0.0
    exhausted: bool = False
    exhaustion_reason: ExhaustionReason | None = None
    abandoned: bool = False
    fallback_started: bool = False
    provider_boundary_verified: bool = False


def _normalized_provider(provider: str) -> str:
    return re.sub(r"^www\.", "", str(provider or "").strip().lower())


def survey_offer_fingerprint(provider: str, offer_identity: str) -> str:
    """Return a provider-scoped, non-sensitive stable offer identity."""
    normalized = re.sub(r"\s+", " ", str(offer_identity or "")).strip().lower()
    payload = f"{_normalized_provider(provider)}|{normalized}"
    return hashlib.sha256(payload.encode("utf-8", "ignore")).hexdigest()[:20]


def _control_structure_fingerprint(selector_map: dict[str, dict]) -> str:
    controls: list[str] = []
    for element in (selector_map or {}).values():
        kind = str(element.get("kind") or element.get("control_type") or "").lower()
        role = str(element.get("control_type") or element.get("role") or "").lower()
        if kind not in {"input", "button", "select", "textarea", "radio", "checkbox"} and role not in {
            "radio", "checkbox", "option", "textbox", "button", "select",
        }:
            continue
        label = " ".join(
            str(element.get(key) or "")
            for key in ("question_key", "text", "name", "aria_label", "group_label")
        )
        label = re.sub(r"\s+", " ", label).strip().lower()[:240]
        controls.append(f"{kind}|{role}|{label}")
    if not controls:
        return ""
    return hashlib.sha256("\n".join(sorted(controls)).encode("utf-8")).hexdigest()[:16]


def logical_survey_state_id(
    *,
    provider: str,
    survey_attempt_id: str,
    current_url: str,
    page_fingerprint: str,
    selector_map: dict[str, dict] | None = None,
) -> str:
    """Build a stable logical identity that ignores raw DOM and element IDs."""
    from agent_first_browse.survey.context import canonical_survey_url

    components = (
        _normalized_provider(provider),
        str(survey_attempt_id or ""),
        canonical_survey_url(current_url),
        str(page_fingerprint or ""),
        _control_structure_fingerprint(selector_map or {}),
    )
    return "|".join(components)


def suppressed_offer_element_ids(
    provider: str,
    selector_map: dict[str, dict],
    failed_offers: list[FailedSurveyOffer | dict[str, Any]],
) -> set[str]:
    """Map run-scoped failed offer identities onto the current snapshot IDs."""
    from agent_first_browse.survey.context import rank_survey_offers

    blocked = {
        str(item.offer_fingerprint if isinstance(item, FailedSurveyOffer) else item.get("offer_fingerprint") or "")
        for item in failed_offers or []
        if _normalized_provider(
            item.provider if isinstance(item, FailedSurveyOffer) else str(item.get("provider") or "")
        ) == _normalized_provider(provider)
    }
    return {
        offer.element_id
        for offer in rank_survey_offers(selector_map)
        if survey_offer_fingerprint(provider, offer.text) in blocked
    }


class SurveyLivenessController:
    """Apply all survey loop detectors to one monotonic state object."""

    def __init__(self, config: SurveyLivenessConfig | None = None):
        self.config = config or SurveyLivenessConfig.from_env()

    @staticmethod
    def _copy(state: SurveyLivenessState) -> SurveyLivenessState:
        return state.model_copy(deep=True)

    def exclude_external_wait(
        self, state: SurveyLivenessState, *, seconds: float
    ) -> SurveyLivenessState:
        """Exclude measured model/provider latency from browser-stall clocks."""
        waited = max(0.0, float(seconds or 0.0))
        if waited <= 0 or state.exhausted:
            return state
        updated = self._copy(state)
        if updated.last_verified_progress_at > 0:
            updated.last_verified_progress_at += waited
        if updated.state_entered_at > 0:
            updated.state_entered_at += waited
        return updated

    def start_attempt(
        self,
        run: SurveyRunLivenessState,
        *,
        provider: str,
        offer_fingerprint: str,
        now: float,
    ) -> tuple[SurveyLivenessState, SurveyRunLivenessState]:
        updated_run = run.model_copy(deep=True)
        updated_run.attempts_started += 1
        attempt_id = f"{updated_run.run_id or 'run'}:survey:{updated_run.attempts_started}"
        if offer_fingerprint:
            updated_run.attempted_survey_fingerprints = (
                [*updated_run.attempted_survey_fingerprints, offer_fingerprint]
            )[-64:]
        attempt = SurveyLivenessState(
            survey_attempt_id=attempt_id,
            provider=_normalized_provider(provider),
            survey_offer_id=offer_fingerprint,
            attempt_started_at=now,
            last_verified_progress_at=now,
            state_entered_at=now,
        )
        return attempt, self._check_run(updated_run, now)

    def bind_offer(
        self,
        state: SurveyLivenessState,
        run: SurveyRunLivenessState,
        *,
        provider: str,
        offer_fingerprint: str,
    ) -> tuple[SurveyLivenessState, SurveyRunLivenessState]:
        """Bind a grounded dashboard offer without creating a second attempt.

        Offer selection is part of the existing dashboard attempt. Binding it
        before execution lets a failed or unverified click be quarantined when
        that attempt is abandoned, while retaining one stable attempt identity.
        """
        normalized_offer = str(offer_fingerprint or "").strip()
        if not normalized_offer or state.exhausted or state.abandoned:
            return state, run
        updated = self._copy(state)
        updated_run = run.model_copy(deep=True)
        updated.provider = _normalized_provider(provider) or updated.provider
        updated.survey_offer_id = normalized_offer
        if normalized_offer not in updated_run.attempted_survey_fingerprints:
            updated_run.attempted_survey_fingerprints = (
                [*updated_run.attempted_survey_fingerprints, normalized_offer]
            )[-64:]
        return updated, updated_run

    def exhaust(
        self,
        state: SurveyLivenessState,
        reason: ExhaustionReason,
        *,
        now: float | None = None,
    ) -> SurveyLivenessState:
        updated = self._copy(state)
        if not updated.exhausted:
            updated.exhausted = True
            updated.exhaustion_reason = reason
        return updated

    def observe_state(
        self,
        state: SurveyLivenessState,
        logical_state_id: str,
        *,
        verified_progress: bool = False,
        now: float,
        step: int | None = None,
        snapshot_revision: str = "",
    ) -> SurveyLivenessState:
        if state.exhausted:
            return state
        updated = self._copy(state)
        previous = updated.logical_state_id
        updated.logical_state_id = logical_state_id
        updated.snapshot_revision = snapshot_revision or updated.snapshot_revision
        if verified_progress:
            updated.last_verified_progress_step = (
                int(step) if step is not None else updated.last_verified_progress_step + 1
            )
            updated.last_verified_progress_at = now
            updated.verified_progress_observed = True
            updated.no_progress_cycles = 0
            updated.same_state_cycles = 0
            updated.text_calls_since_progress = 0
            updated.correction_calls_since_progress = 0
            updated.vision_calls_since_progress = 0
            updated.total_model_calls_since_progress = 0
            updated.recovery_attempts_since_progress = 0
            updated.rollbacks_since_progress = 0
            updated.held_action_signatures = {}
            updated.outcome_history = []
            # A verifier-confirmed question/stage transition outranks shape
            # recurrence. Survey engines legitimately reuse or alternate a
            # small set of templates, so prior layouts cannot turn verified
            # forward progress into a loop diagnosis.
            updated.state_history = [logical_state_id] if logical_state_id else []
            updated.state_entered_at = now
            updated.tactic_index = 0
            return updated

        if logical_state_id:
            if logical_state_id == previous:
                updated.same_state_cycles += 1
            else:
                updated.same_state_cycles = 0
            updated.state_history = [*updated.state_history, logical_state_id][
                -self.config.state_history_limit:
            ]
        if (
            updated.tactic_index >= self.config.min_cycles_before_loop_exhaustion
            and self._has_repeated_state_cycle(updated.state_history)
        ):
            return self.exhaust(updated, ExhaustionReason.STATE_CYCLE, now=now)
        if (
            updated.tactic_index >= self.config.min_cycles_before_loop_exhaustion
            and logical_state_id
            and updated.state_entered_at > 0
            and now - updated.state_entered_at >= self.config.max_state_dwell_seconds
        ):
            return self.exhaust(updated, ExhaustionReason.STATE_DWELL_EXHAUSTED, now=now)
        return self._check_hard_time(updated, now)

    def mark_verified_progress(
        self, state: SurveyLivenessState, *, now: float, step: int
    ) -> SurveyLivenessState:
        """Reset per-state budgets from verifier-owned browser evidence only."""
        if state.exhausted:
            return state
        updated = self._copy(state)
        updated.last_verified_progress_step = int(step)
        updated.last_verified_progress_at = now
        updated.verified_progress_observed = True
        updated.no_progress_cycles = 0
        updated.same_state_cycles = 0
        updated.text_calls_since_progress = 0
        updated.correction_calls_since_progress = 0
        updated.vision_calls_since_progress = 0
        updated.total_model_calls_since_progress = 0
        updated.recovery_attempts_since_progress = 0
        updated.rollbacks_since_progress = 0
        updated.held_action_signatures = {}
        updated.outcome_history = []
        updated.tactic_index = 0
        return updated

    @staticmethod
    def _has_repeated_state_cycle(history: list[str]) -> bool:
        if len(history) >= 3 and history[-1] == history[-2] == history[-3]:
            return True
        for width in range(2, min(3, len(history) // 2) + 1):
            if history[-width:] == history[-2 * width:-width]:
                return True
        return False

    def begin_cycle(
        self,
        state: SurveyLivenessState,
        *,
        kind: Literal["decision", "recovery", "rollback"] = "decision",
        now: float,
    ) -> SurveyLivenessState:
        if state.exhausted:
            return state
        updated = self._copy(state)
        updated.no_progress_cycles += 1
        updated.tactic_index += 1
        if updated.no_progress_cycles >= self.config.max_no_progress_cycles:
            return self.exhaust(updated, ExhaustionReason.NO_PROGRESS_BUDGET, now=now)
        if updated.no_progress_cycles >= self.config.hard_max_cycles_without_progress:
            return self.exhaust(updated, ExhaustionReason.HARD_LIVENESS_BREAKER, now=now)
        return self._check_hard_time(updated, now)

    def record_outcome(
        self,
        state: SurveyLivenessState,
        *,
        action: str,
        element_id: str | None,
        outcome: str,
        snapshot_revision: str,
        now: float,
    ) -> SurveyLivenessState:
        if state.exhausted:
            return state
        updated = self._copy(state)
        normalized_outcome = self._outcome_class(outcome)
        signature = "|".join((
            updated.logical_state_id,
            str(action or "").strip().lower(),
            str(element_id or ""),
            normalized_outcome,
        ))
        updated.outcome_history = [*updated.outcome_history, normalized_outcome][
            -self.config.outcome_history_limit:
        ]
        failed = not normalized_outcome.startswith(("VERIFIED_PROGRESS", "COMPLETED", "DISQUALIFIED"))
        if failed:
            updated.held_action_signatures[signature] = (
                int(updated.held_action_signatures.get(signature, 0)) + 1
            )
            if (
                updated.held_action_signatures[signature] >= 2
                and updated.tactic_index >= self.config.min_cycles_before_loop_exhaustion
            ):
                reason = (
                    ExhaustionReason.VERIFICATION_LOOP
                    if "VERIFICATION" in normalized_outcome
                    else ExhaustionReason.IDENTICAL_ACTION_LOOP
                )
                return self.exhaust(updated, reason, now=now)
            loop_outcomes = {
                "SURVEY_GATE_HOLD", "RECOVERY_NO_CHANGE", "VERIFICATION_FAILED",
                "STALE_ELEMENT", "NO_STATE_CHANGE", "NAVIGATION_RETURNED_TO_SAME_STATE",
                "VERIFICATION_PENDING",
            }
            if (
                normalized_outcome in loop_outcomes
                and updated.outcome_history.count(normalized_outcome) >= 3
                and updated.tactic_index >= self.config.min_cycles_before_loop_exhaustion
            ):
                return self.exhaust(updated, ExhaustionReason.VERIFICATION_LOOP, now=now)
        return self._check_hard_time(updated, now)

    @staticmethod
    def _outcome_class(outcome: str) -> str:
        """Collapse noisy executor prose into stable semantic failure classes."""
        value = re.sub(r"\s+", "_", str(outcome or "").strip().upper())[:240]
        if "SURVEY_GATE_HOLD" in value:
            return "SURVEY_GATE_HOLD"
        if "RECOVERY" in value and ("NO_CHANGE" in value or "UNCHANGED" in value):
            return "RECOVERY_NO_CHANGE"
        if "NAVIGATION" in value and ("SAME_STATE" in value or "CYCLE" in value):
            return "NAVIGATION_RETURNED_TO_SAME_STATE"
        if "STALE" in value:
            return "STALE_ELEMENT"
        if "VERIFICATION_PENDING" in value or "DISPATCHED_ONCE" in value:
            return "VERIFICATION_PENDING"
        if value.startswith("→_OK") or any(
            marker in value for marker in ("NO_STATE_CHANGE", "NO-OP", "NO_EFFECT", "INEFFECTIVE")
        ):
            return "NO_STATE_CHANGE"
        if any(marker in value for marker in ("FAILED", "CONTRADICT", "REJECT", "RETRY", "ROLLBACK")):
            return "VERIFICATION_FAILED"
        return value or "UNKNOWN"

    def record_recovery(
        self, state: SurveyLivenessState, *, changed_state: bool, now: float
    ) -> SurveyLivenessState:
        if state.exhausted:
            return state
        updated = self._copy(state)
        updated.recovery_attempts_since_progress += 1
        updated.tactic_index += 1
        if not changed_state and (
            updated.recovery_attempts_since_progress >= self.config.max_recoveries_without_progress
        ):
            return self.exhaust(updated, ExhaustionReason.RECOVERY_EXHAUSTED, now=now)
        return self._check_hard_time(updated, now)

    def record_rollback(
        self, state: SurveyLivenessState, *, changed_state: bool, now: float
    ) -> SurveyLivenessState:
        if state.exhausted:
            return state
        updated = self._copy(state)
        updated.rollbacks_since_progress += 1
        updated.tactic_index += 1
        if not changed_state and (
            updated.rollbacks_since_progress >= self.config.max_rollbacks_without_progress
        ):
            return self.exhaust(updated, ExhaustionReason.ROLLBACK_EXHAUSTED, now=now)
        return self._check_hard_time(updated, now)

    def record_model_call(
        self,
        state: SurveyLivenessState,
        run: SurveyRunLivenessState,
        *,
        kind: Literal["text", "correction", "vision"],
        model: str = "",
        now: float | None = None,
    ) -> tuple[SurveyLivenessState, SurveyRunLivenessState]:
        if state.exhausted or run.exhausted:
            return state, run
        updated = self._copy(state)
        updated_run = run.model_copy(deep=True)
        observed_at = time.time() if now is None else float(now)
        updated = self._check_hard_time(updated, observed_at)
        if updated.exhausted:
            return updated, updated_run
        next_text = updated.text_calls_since_progress + (kind == "text")
        next_correction = updated.correction_calls_since_progress + (kind == "correction")
        next_vision = updated.vision_calls_since_progress + (kind == "vision")
        next_total = updated.total_model_calls_since_progress + 1
        model_call_limit = (
            self.config.max_model_calls_per_state
            if updated.verified_progress_observed
            else max(
                self.config.max_model_calls_per_state,
                self.config.max_model_calls_before_progress,
            )
        )
        over_budget = (
            next_text > self.config.max_text_calls_per_state
            or next_correction > self.config.max_correction_calls_per_state
            or next_vision > self.config.max_vision_calls_per_state
            or next_total > model_call_limit
        )
        if over_budget:
            updated = self.exhaust(updated, ExhaustionReason.MODEL_BUDGET_EXHAUSTED)
            return updated, updated_run
        updated.text_calls_since_progress = int(next_text)
        updated.correction_calls_since_progress = int(next_correction)
        updated.vision_calls_since_progress = int(next_vision)
        updated.total_model_calls_since_progress = next_total
        updated_run.total_model_calls_without_completion += 1
        return updated, updated_run

    def abandon_attempt(
        self,
        state: SurveyLivenessState,
        run: SurveyRunLivenessState,
        *,
        now: float,
    ) -> tuple[SurveyLivenessState, SurveyRunLivenessState]:
        updated = self._copy(state)
        updated_run = run.model_copy(deep=True)
        if updated.abandoned:
            return updated, updated_run
        updated.abandoned = True
        updated.fallback_started = True
        updated_run.provider_return_count += 1
        if updated.exhausted:
            updated_run.consecutive_exhausted_surveys += 1
            if updated.survey_offer_id and not any(
                item.provider == updated.provider
                and item.offer_fingerprint == updated.survey_offer_id
                for item in updated_run.failed_offers
            ):
                updated_run.failed_offers.append(FailedSurveyOffer(
                    provider=updated.provider,
                    offer_fingerprint=updated.survey_offer_id,
                    survey_url_or_offer_identity=updated.logical_state_id[:240],
                    failure_reason=(updated.exhaustion_reason or ExhaustionReason.HARD_LIVENESS_BREAKER).value,
                    failed_at=now,
                ))
                updated_run.failed_offers = updated_run.failed_offers[-64:]
        return updated, self._check_run(updated_run, now)

    def quarantine_offer(
        self,
        state: SurveyLivenessState,
        run: SurveyRunLivenessState,
        *,
        failure_reason: str,
        now: float,
    ) -> SurveyRunLivenessState:
        """Suppress a grounded offer after an unverified selection attempt."""
        if not state.survey_offer_id:
            return run
        updated_run = run.model_copy(deep=True)
        if any(
            item.provider == state.provider
            and item.offer_fingerprint == state.survey_offer_id
            for item in updated_run.failed_offers
        ):
            return updated_run
        updated_run.failed_offers.append(FailedSurveyOffer(
            provider=state.provider,
            offer_fingerprint=state.survey_offer_id,
            survey_url_or_offer_identity=state.logical_state_id[:240],
            failure_reason=self._outcome_class(failure_reason),
            failed_at=now,
        ))
        updated_run.failed_offers = updated_run.failed_offers[-64:]
        return updated_run

    def complete_attempt(
        self, state: SurveyLivenessState, run: SurveyRunLivenessState, *, now: float
    ) -> tuple[SurveyLivenessState, SurveyRunLivenessState]:
        updated = self._copy(state)
        updated_run = run.model_copy(deep=True)
        updated_run.consecutive_exhausted_surveys = 0
        updated_run.total_model_calls_without_completion = 0
        updated_run.last_completion_at = now
        return updated, updated_run

    def retire_abandoned_attempt(self, state: SurveyLivenessState) -> SurveyLivenessState:
        """Clear a verified boundary transition so the attempt cannot fall back twice."""
        if not (state.abandoned and state.provider_boundary_verified):
            return state
        return SurveyLivenessState()

    def _check_hard_time(
        self, state: SurveyLivenessState, now: float
    ) -> SurveyLivenessState:
        if (
            not state.exhausted
            and state.tactic_index >= self.config.min_cycles_before_loop_exhaustion
            and state.last_verified_progress_at > 0
            and now - state.last_verified_progress_at >= self.config.hard_max_seconds_without_progress
        ):
            return self.exhaust(state, ExhaustionReason.HARD_LIVENESS_BREAKER, now=now)
        return state

    def _check_run(
        self, run: SurveyRunLivenessState, now: float
    ) -> SurveyRunLivenessState:
        updated = run.model_copy(deep=True)
        anchor = updated.last_completion_at or updated.started_at
        if (
            updated.consecutive_exhausted_surveys >= self.config.max_consecutive_exhausted_surveys
            or updated.provider_return_count >= self.config.max_provider_returns
            or updated.total_model_calls_without_completion >= self.config.max_run_model_calls_without_completion
            or (anchor > 0 and now - anchor >= self.config.max_run_seconds_without_completion)
        ):
            updated.exhausted = True
            updated.exhaustion_reason = ExhaustionReason.RUN_LIVENESS_EXHAUSTED
        return updated

    def check_run(self, run: SurveyRunLivenessState, *, now: float) -> SurveyRunLivenessState:
        """Apply the run-level wall-clock/counter breaker before a new cycle."""
        return self._check_run(run, now)

    def reopen_continuous_window(
        self, run: SurveyRunLivenessState, *, now: float
    ) -> SurveyRunLivenessState:
        """Open a fresh autonomous work window after a run guard trips.

        Attempt-level budgets remain hard safety boundaries. Run-level limits
        are rolling protection against one hot loop, not a terminal condition
        for continuous survey sessions: callers may reset the window while
        retaining failed-offer history and completion accounting.
        """
        checked = self._check_run(run, now)
        if not checked.exhausted:
            return checked
        return checked.model_copy(update={
            "consecutive_exhausted_surveys": 0,
            "provider_return_count": 0,
            "total_model_calls_without_completion": 0,
            "last_completion_at": now,
            "exhausted": False,
            "exhaustion_reason": None,
        })

    def check_attempt(
        self, state: SurveyLivenessState, *, now: float
    ) -> SurveyLivenessState:
        """Apply the wall-clock breaker after the deliberation floor is met."""
        return self._check_hard_time(state, now)

    def diagnostic(self, state: SurveyLivenessState, run: SurveyRunLivenessState) -> dict[str, Any]:
        """Allowlisted structured fields for one liveness event."""
        return {
            "event": "survey_liveness",
            "run_id": run.run_id,
            "survey_attempt_id": state.survey_attempt_id,
            "survey_offer_id": state.survey_offer_id,
            "snapshot_revision": state.snapshot_revision,
            "logical_state_id": state.logical_state_id,
            "no_progress_cycles": state.no_progress_cycles,
            "same_state_cycles": state.same_state_cycles,
            "text_calls_since_progress": state.text_calls_since_progress,
            "correction_calls_since_progress": state.correction_calls_since_progress,
            "vision_calls_since_progress": state.vision_calls_since_progress,
            "total_model_calls_since_progress": state.total_model_calls_since_progress,
            "recoveries_since_progress": state.recovery_attempts_since_progress,
            "rollbacks_since_progress": state.rollbacks_since_progress,
            "state_history": state.state_history,
            "outcome_history": state.outcome_history,
            "tactic_index": state.tactic_index,
            "liveness_budget_remaining": max(
                0, self.config.max_no_progress_cycles - state.no_progress_cycles
            ),
            "liveness_exhaustion_reason": (
                state.exhaustion_reason.value if state.exhaustion_reason else ""
            ),
            "survey_abandoned": state.abandoned,
            "provider_boundary_verified": state.provider_boundary_verified,
            "failed_offer_suppressed": any(
                item.provider == state.provider
                and item.offer_fingerprint == state.survey_offer_id
                for item in run.failed_offers
            ),
            "run_liveness_exhausted": run.exhausted,
        }


def liveness_json(state: SurveyLivenessState, run: SurveyRunLivenessState) -> str:
    return json.dumps(
        SurveyLivenessController().diagnostic(state, run),
        separators=(",", ":"),
        sort_keys=True,
    )


__all__ = [
    "ExhaustionReason",
    "FailedSurveyOffer",
    "SurveyLivenessConfig",
    "SurveyLivenessController",
    "SurveyLivenessState",
    "SurveyRunLivenessState",
    "liveness_json",
    "logical_survey_state_id",
    "suppressed_offer_element_ids",
    "survey_offer_fingerprint",
]
