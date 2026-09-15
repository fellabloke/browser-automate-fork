"""Deterministic contracts for survey-attempt and run-level liveness."""

from __future__ import annotations

import asyncio
import time

from agent_first_browse.agent import graph as brain_graph
from agent_first_browse.agent.routing import route_to_worker, verdict_router
from agent_first_browse.survey.liveness import (
    ExhaustionReason,
    SurveyLivenessConfig,
    SurveyLivenessController,
    SurveyRunLivenessState,
    logical_survey_state_id,
    suppressed_offer_element_ids,
    survey_offer_fingerprint,
)
from agent_first_browse.verification.overwatch import overwatch_node
from agent_first_browse.workers import decision as decision_worker
from agent_first_browse.workers.decision import invoke_worker


def _controller(**overrides) -> SurveyLivenessController:
    values = {
        "max_no_progress_cycles": 6,
        "max_state_dwell_seconds": 60.0,
        "max_text_calls_per_state": 2,
        "max_correction_calls_per_state": 2,
        "max_vision_calls_per_state": 2,
        "max_model_calls_per_state": 6,
        "max_recoveries_without_progress": 2,
        "max_rollbacks_without_progress": 3,
        "min_cycles_before_loop_exhaustion": 4,
        "hard_max_cycles_without_progress": 8,
        "hard_max_seconds_without_progress": 90.0,
        "max_consecutive_exhausted_surveys": 3,
        "max_provider_returns": 6,
        "max_run_model_calls_without_completion": 24,
        "max_run_seconds_without_completion": 900.0,
    }
    values.update(overrides)
    return SurveyLivenessController(SurveyLivenessConfig(**values))


def _attempt(controller: SurveyLivenessController, *, offer: str = "offer-x"):
    run = SurveyRunLivenessState(run_id="run-1", started_at=100.0, last_completion_at=100.0)
    attempt, run = controller.start_attempt(
        run, provider="panel.test", offer_fingerprint=offer, now=100.0
    )
    attempt = controller.observe_state(attempt, "panel.test|attempt|question-a", now=100.0)
    return attempt, run


def _failed_cycle(controller, attempt, verb, element_id, outcome, *, now):
    attempt = controller.begin_cycle(attempt, kind="decision", now=now)
    return controller.record_outcome(
        attempt,
        action=verb,
        element_id=element_id,
        outcome=outcome,
        snapshot_revision="snapshot-a",
        now=now,
    )


def test_second_identical_held_action_requests_another_tactic_before_abandonment():
    controller = _controller()
    attempt, _run = _attempt(controller)
    attempt = _failed_cycle(
        controller, attempt, "click", "e1", "SURVEY_GATE_HOLD", now=101.0
    )
    assert not attempt.exhausted

    attempt = _failed_cycle(
        controller, attempt, "click", "e1", "SURVEY_GATE_HOLD", now=102.0
    )

    assert not attempt.exhausted
    assert attempt.held_action_signatures
    assert route_to_worker({
        "continuous_survey_mode": True,
        "survey_liveness": attempt.model_dump(mode="json"),
        "plan_steps": [],
    }) == "interactor"


def test_varying_actions_same_state_consume_global_budget():
    controller = _controller(max_no_progress_cycles=5)
    attempt, _run = _attempt(controller)
    for index, verb in enumerate(("inspect", "scroll", "wait", "vision", "click"), 1):
        attempt = _failed_cycle(
            controller, attempt, verb, f"e{index}", f"OUTCOME_{index}", now=100.0 + index
        )
    assert attempt.exhausted
    assert attempt.exhaustion_reason == ExhaustionReason.NO_PROGRESS_BUDGET


def test_ab_state_cycle_exhausts_attempt():
    controller = _controller()
    attempt, _run = _attempt(controller)
    for index, state_id in enumerate(("A", "B", "A", "B"), 1):
        attempt = controller.begin_cycle(attempt, now=100.0 + index)
        attempt = controller.observe_state(attempt, state_id, now=100.0 + index)
    assert attempt.exhausted
    assert attempt.exhaustion_reason == ExhaustionReason.STATE_CYCLE


def test_verified_progress_is_never_relabelled_as_a_state_cycle():
    controller = _controller()
    attempt, _run = _attempt(controller)
    for index, state_id in enumerate(("A", "B", "A", "B", "A", "B"), 1):
        attempt = controller.observe_state(
            attempt,
            state_id,
            verified_progress=True,
            now=100.0 + index,
            step=index,
        )

    assert not attempt.exhausted
    assert attempt.exhaustion_reason is None
    assert attempt.no_progress_cycles == 0


def test_default_rollback_budget_allows_multiple_recovery_methods(monkeypatch):
    monkeypatch.delenv("SURVEY_MAX_ROLLBACKS_WITHOUT_PROGRESS", raising=False)
    controller = SurveyLivenessController()
    attempt, _run = _attempt(controller)

    first = controller.record_rollback(attempt, changed_state=False, now=101.0)
    second = controller.record_rollback(first, changed_state=False, now=102.0)

    assert not first.exhausted
    assert not second.exhausted
    assert second.rollbacks_since_progress == 2


def test_three_repeated_states_exhaust_as_state_cycle():
    controller = _controller()
    attempt, _run = _attempt(controller)
    for index in range(1, 5):
        attempt = controller.begin_cycle(attempt, now=100.0 + index)
        attempt = controller.observe_state(attempt, "A", now=100.0 + index)
    assert attempt.exhausted
    assert attempt.exhaustion_reason == ExhaustionReason.STATE_CYCLE


def test_abc_state_cycle_exhausts_attempt():
    controller = _controller(max_no_progress_cycles=8)
    attempt, _run = _attempt(controller)
    for index, state_id in enumerate(("A", "B", "C", "A", "B", "C"), 1):
        attempt = controller.begin_cycle(attempt, now=100.0 + index)
        attempt = controller.observe_state(attempt, state_id, now=100.0 + index)
    assert attempt.exhausted
    assert attempt.exhaustion_reason == ExhaustionReason.STATE_CYCLE


def test_verified_ab_template_reuse_resets_cycle_history():
    controller = _controller()
    attempt, _run = _attempt(controller)
    for index, state_id in enumerate(("A", "B", "A", "B"), 1):
        attempt = controller.observe_state(
            attempt, state_id, verified_progress=True, now=100.0 + index
        )
    assert not attempt.exhausted
    assert attempt.exhaustion_reason is None
    assert attempt.state_history == ["B"]


def test_recovery_loop_is_finite_and_exhausts_without_model_calls():
    controller = _controller(max_recoveries_without_progress=2)
    attempt, _run = _attempt(controller)
    attempt = controller.record_recovery(attempt, changed_state=False, now=101.0)
    attempt = controller.record_recovery(attempt, changed_state=False, now=102.0)
    assert attempt.exhausted
    assert attempt.exhaustion_reason == ExhaustionReason.RECOVERY_EXHAUSTED
    assert attempt.text_calls_since_progress == 0
    assert attempt.vision_calls_since_progress == 0


def test_rollback_does_not_reset_liveness_and_is_bounded():
    controller = _controller(max_rollbacks_without_progress=1)
    attempt, _run = _attempt(controller)
    attempt = _failed_cycle(controller, attempt, "click", "e2", "VERIFICATION_FAILED", now=101.0)
    cycles = attempt.no_progress_cycles
    attempt = controller.record_rollback(attempt, changed_state=False, now=102.0)
    assert attempt.exhausted
    assert attempt.exhaustion_reason == ExhaustionReason.ROLLBACK_EXHAUSTED
    assert attempt.no_progress_cycles >= cycles


def test_liveness_fallback_is_a_registered_rollback_and_recovery_graph_target():
    graph = brain_graph.build_brain_graph().compile().get_graph()
    fallback_sources = {
        edge.source
        for edge in graph.edges
        if edge.target == "survey_fallback"
    }

    assert {"rollback", "recovery"} <= fallback_sources


def test_provider_or_model_switch_does_not_reset_logical_state_budget():
    controller = _controller(
        max_model_calls_per_state=3,
        max_model_calls_before_progress=3,
    )
    attempt, run = _attempt(controller)
    attempt, run = controller.record_model_call(attempt, run, kind="text", model="a/model-1", now=101.0)
    attempt, run = controller.record_model_call(attempt, run, kind="correction", model="b/model-2", now=102.0)
    attempt, run = controller.record_model_call(attempt, run, kind="vision", model="c/model-3", now=103.0)
    assert not attempt.exhausted
    attempt, run = controller.record_model_call(attempt, run, kind="text", model="a/model-1", now=104.0)
    assert attempt.exhausted
    assert attempt.exhaustion_reason == ExhaustionReason.MODEL_BUDGET_EXHAUSTED
    assert attempt.total_model_calls_since_progress == 3
    assert run.total_model_calls_without_completion == 3


def test_meaningless_dom_mutation_does_not_change_logical_state_or_reset_budget():
    controller = _controller()
    first = logical_survey_state_id(
        provider="panel.test", survey_attempt_id="attempt-1",
        current_url="https://survey.test/q?token=one#top",
        page_fingerprint="question-one",
        selector_map={"e1": {"kind": "radio", "text": "Yes", "selected": False}},
    )
    mutated = logical_survey_state_id(
        provider="panel.test", survey_attempt_id="attempt-1",
        current_url="https://survey.test/q?token=two#animated",
        page_fingerprint="question-one",
        selector_map={"e99": {"kind": "radio", "text": "Yes", "selected": True}},
    )
    assert first == mutated
    attempt, _run = _attempt(controller)
    attempt = controller.begin_cycle(attempt, kind="decision", now=101.0)
    attempt = controller.observe_state(attempt, attempt.logical_state_id, now=102.0)
    assert attempt.no_progress_cycles == 1


def test_unverified_fingerprint_churn_cannot_reset_state_dwell_clock():
    controller = _controller(max_state_dwell_seconds=45.0)
    attempt, _run = _attempt(controller)
    for index in range(4):
        attempt = controller.begin_cycle(attempt, now=101.0 + index)
    churned = controller.observe_state(
        attempt,
        "panel.test|attempt|volatile-fingerprint-2",
        verified_progress=False,
        now=145.0,
    )
    assert churned.exhausted
    assert churned.exhaustion_reason == ExhaustionReason.STATE_DWELL_EXHAUSTED


def test_genuine_question_transition_resets_only_attempt_progress_budgets():
    controller = _controller()
    attempt, run = _attempt(controller)
    attempt = controller.begin_cycle(attempt, kind="decision", now=101.0)
    attempt, run = controller.record_model_call(attempt, run, kind="text", model="model-a", now=101.5)
    attempt = controller.record_recovery(attempt, changed_state=False, now=102.0)

    attempt = controller.observe_state(
        attempt, "panel.test|attempt|question-b", verified_progress=True, now=103.0
    )

    assert not attempt.exhausted
    assert attempt.no_progress_cycles == 0
    assert attempt.text_calls_since_progress == 0
    assert attempt.recovery_attempts_since_progress == 0
    assert attempt.logical_state_id.endswith("question-b")
    assert run.total_model_calls_without_completion == 1


def test_consent_to_first_question_is_verified_progress():
    controller = _controller()
    attempt, _run = _attempt(controller)
    attempt = controller.begin_cycle(attempt, kind="decision", now=101.0)
    attempt = controller.observe_state(
        attempt, "panel.test|attempt|question-1", verified_progress=True, now=102.0
    )
    assert attempt.no_progress_cycles == 0
    assert attempt.last_verified_progress_at == 102.0


def test_uncertain_click_gets_no_progress_credit_and_can_exhaust():
    controller = _controller(max_no_progress_cycles=2)
    attempt, _run = _attempt(controller)
    attempt = _failed_cycle(
        controller, attempt, "click", "e1", "VERIFICATION_PENDING", now=101.0
    )
    assert not attempt.exhausted
    attempt = _failed_cycle(
        controller, attempt, "click", "e2", "VERIFICATION_PENDING", now=102.0
    )
    assert attempt.exhausted
    assert attempt.last_verified_progress_step == 0


def test_different_actions_with_same_failed_outcome_trigger_outcome_loop():
    controller = _controller(max_no_progress_cycles=20)
    attempt, _run = _attempt(controller)
    for index, action in enumerate(("scroll", "wait", "click", "press_key"), 1):
        attempt = controller.begin_cycle(attempt, kind="decision", now=100.0 + index)
        attempt = controller.record_outcome(
            attempt, action=action, element_id=f"e{index}", outcome="NO_STATE_CHANGE",
            snapshot_revision="snapshot-a", now=100.0 + index,
        )
    assert attempt.exhausted
    assert attempt.exhaustion_reason == ExhaustionReason.VERIFICATION_LOOP


def test_hard_breaker_exhausts_when_specialized_detectors_do_not():
    controller = _controller(
        max_no_progress_cycles=99,
        max_state_dwell_seconds=999.0,
        hard_max_cycles_without_progress=3,
        hard_max_seconds_without_progress=999.0,
    )
    attempt, _run = _attempt(controller)
    for index in range(3):
        attempt = controller.begin_cycle(attempt, kind="decision", now=101.0 + index)
        attempt = controller.record_outcome(
            attempt, action=f"different-{index}", element_id=f"e{index}",
            outcome=f"different-outcome-{index}", snapshot_revision="s", now=101.0 + index,
        )
    assert attempt.exhausted
    assert attempt.exhaustion_reason == ExhaustionReason.HARD_LIVENESS_BREAKER


def test_failed_offer_is_suppressed_and_selector_returns_another_offer():
    controller = _controller()
    failed_fp = survey_offer_fingerprint("panel.test", "£1.00 • 10 minutes")
    attempt, run = _attempt(controller, offer=failed_fp)
    attempt = controller.exhaust(attempt, ExhaustionReason.NO_PROGRESS_BUDGET, now=110.0)
    attempt, run = controller.abandon_attempt(attempt, run, now=111.0)
    selector_map = {
        "e1": {"text": "£1.00 • 10 minutes", "kind": "button"},
        "e2": {"text": "£0.80 • 10 minutes", "kind": "button"},
    }
    suppressed = suppressed_offer_element_ids("panel.test", selector_map, run.failed_offers)
    assert suppressed == {"e1"}
    assert "e2" not in suppressed
    assert attempt.abandoned
    assert run.provider_return_count == 1


def test_recycled_element_id_on_new_question_has_clean_repetition_history():
    controller = _controller()
    attempt, _run = _attempt(controller)
    attempt = _failed_cycle(controller, attempt, "click", "e1", "SURVEY_GATE_HOLD", now=101.0)
    attempt = controller.observe_state(
        attempt, "panel.test|attempt|question-b", verified_progress=True, now=102.0
    )
    attempt = _failed_cycle(controller, attempt, "click", "e1", "SURVEY_GATE_HOLD", now=103.0)
    assert not attempt.exhausted
    assert max(attempt.held_action_signatures.values()) == 1


def test_run_level_survey_cycle_terminates_after_bounded_exhaustions():
    controller = _controller(max_consecutive_exhausted_surveys=2)
    run = SurveyRunLivenessState(run_id="run-1", started_at=100.0, last_completion_at=100.0)
    for index, offer in enumerate(("offer-a", "offer-b"), 1):
        attempt, run = controller.start_attempt(
            run, provider="panel.test", offer_fingerprint=offer, now=100.0 + index
        )
        attempt = controller.exhaust(attempt, ExhaustionReason.NO_PROGRESS_BUDGET, now=110.0 + index)
        _attempt_state, run = controller.abandon_attempt(attempt, run, now=111.0 + index)
    assert run.exhausted
    assert run.exhaustion_reason == ExhaustionReason.RUN_LIVENESS_EXHAUSTED


def test_continuous_run_window_reopens_after_run_guard_without_losing_failures():
    controller = _controller(max_consecutive_exhausted_surveys=1)
    run = SurveyRunLivenessState(
        run_id="run-1",
        started_at=100.0,
        last_completion_at=100.0,
        consecutive_exhausted_surveys=1,
        failed_offers=[{
            "provider": "panel.test",
            "offer_fingerprint": "failed-offer",
            "failure_reason": "NO_PROGRESS_BUDGET",
            "failed_at": 110.0,
        }],
    )

    reopened = controller.reopen_continuous_window(run, now=120.0)

    assert reopened.exhausted is False
    assert reopened.exhaustion_reason is None
    assert reopened.consecutive_exhausted_surveys == 0
    assert reopened.provider_return_count == 0
    assert reopened.total_model_calls_without_completion == 0
    assert reopened.failed_offers[0].offer_fingerprint == "failed-offer"
    assert reopened.last_completion_at == 120.0


def test_state_dwell_budget_uses_monotonic_observation_time():
    controller = _controller(max_state_dwell_seconds=45.0)
    attempt, _run = _attempt(controller)
    for index in range(4):
        attempt = controller.begin_cycle(attempt, now=101.0 + index)
    attempt = controller.observe_state(attempt, attempt.logical_state_id, now=145.0)
    assert attempt.exhausted
    assert attempt.exhaustion_reason == ExhaustionReason.STATE_DWELL_EXHAUSTED


def test_wall_clock_does_not_preempt_minimum_deliberation_cycles():
    controller = _controller(
        max_state_dwell_seconds=10.0,
        hard_max_seconds_without_progress=15.0,
        min_cycles_before_loop_exhaustion=4,
    )
    attempt, _run = _attempt(controller)

    observed = controller.observe_state(
        attempt,
        attempt.logical_state_id,
        now=120.0,
    )

    assert not observed.exhausted


def test_model_thinking_time_does_not_consume_browser_stall_deadlines():
    controller = _controller(max_state_dwell_seconds=60, hard_max_seconds_without_progress=90)
    attempt, _run = _attempt(controller)

    shifted = controller.exclude_external_wait(attempt, seconds=80.0)
    observed = controller.observe_state(
        shifted,
        shifted.logical_state_id,
        now=190.0,
    )

    assert not observed.exhausted
    assert observed.state_entered_at == 180.0
    assert observed.last_verified_progress_at == 180.0


def test_coordinate_validation_can_follow_one_vision_consult_without_exhausting_attempt():
    controller = _controller(max_model_calls_per_state=3, max_vision_calls_per_state=1)
    attempt, run = _attempt(controller)
    attempt, run = controller.record_model_call(
        attempt, run, kind="text", now=101.0
    )
    attempt, run = controller.record_model_call(
        attempt, run, kind="vision", now=102.0
    )
    attempt, run = controller.record_model_call(
        attempt, run, kind="correction", now=103.0
    )

    assert not attempt.exhausted
    assert attempt.vision_calls_since_progress == 1
    assert attempt.correction_calls_since_progress == 1
    assert attempt.total_model_calls_since_progress == 3


def test_coordinate_validation_is_accounted_as_correction_budget(monkeypatch):
    observed = {}

    async def fake_screenshot(*_args, **_kwargs):
        return {"ok": True, "base64": "image", "width": 100, "height": 100}

    async def fake_invoke(*args, **kwargs):
        observed["liveness_kind"] = kwargs.get("_liveness_kind")
        response_type = args[2]
        return response_type(
            element_at_point="Computer/Software",
            matches_target=True,
            confidence=0.95,
            reasoning="matches",
        ), "test-vision"

    monkeypatch.setattr(
        "agent_first_browse.actions.tools.mcp_screenshot", fake_screenshot
    )
    valid, _reason = asyncio.run(decision_worker._validate_coord_click(
        fake_invoke,
        ["vision"],
        None,
        None,
        x=10,
        y=20,
        intended_target="Computer/Software",
        objective="Complete surveys",
        liveness_kind="correction",
    ))

    assert valid
    assert observed["liveness_kind"] == "correction"


def test_first_question_gets_entry_model_grace_before_normal_state_budget():
    controller = _controller(
        max_text_calls_per_state=4,
        max_correction_calls_per_state=4,
        max_vision_calls_per_state=4,
        max_model_calls_per_state=3,
        max_model_calls_before_progress=6,
    )
    attempt, run = _attempt(controller)
    for index in range(4):
        attempt, run = controller.record_model_call(
            attempt, run, kind="text", now=101.0 + index
        )

    assert not attempt.exhausted
    assert attempt.total_model_calls_since_progress == 4
    assert attempt.verified_progress_observed is False


def test_overwatch_rejects_stale_attempt_before_any_execution():
    updates = asyncio.run(overwatch_node({
        "continuous_survey_mode": True,
        "survey_attempt_id": "attempt-new",
        "survey_liveness": {
            "survey_attempt_id": "attempt-new",
            "logical_state_id": "state-new",
            "exhausted": False,
        },
        "proposed_action": {
            "verb": "click", "element_id": "e1",
            "survey_attempt_id": "attempt-old",
            "logical_state_id": "state-old",
            "snapshot_revision": "snapshot-1",
        },
        "snapshot_revision": "snapshot-1",
    }, page=None, critic=None))
    assert updates["overwatch_verdict"] == "retry"
    assert updates["action_outcome"] == "STALE_SURVEY_ATTEMPT"


def test_overwatch_rejects_stale_snapshot_before_any_execution():
    updates = asyncio.run(overwatch_node({
        "continuous_survey_mode": True,
        "survey_attempt_id": "attempt-current",
        "survey_liveness": {
            "survey_attempt_id": "attempt-current",
            "logical_state_id": "state-current",
            "snapshot_revision": "snapshot-new",
            "exhausted": False,
        },
        "proposed_action": {
            "verb": "click", "element_id": "e1",
            "survey_attempt_id": "attempt-current",
            "logical_state_id": "state-current",
            "snapshot_revision": "snapshot-old",
        },
        "snapshot_revision": "snapshot-new",
    }, page=None, critic=None))
    assert updates["overwatch_verdict"] == "retry"
    assert updates["action_outcome"] == "STALE_SNAPSHOT_REVISION"


def test_run_exhaustion_reopens_continuous_session_without_terminal_finalize():
    controller = _controller()
    attempt, run = _attempt(controller)
    run.exhausted = True
    run.exhaustion_reason = ExhaustionReason.RUN_LIVENESS_EXHAUSTED
    state = brain_graph.BrainState(
        objective="Complete surveys", continuous_survey_mode=True,
        survey_attempt_id=attempt.survey_attempt_id,
        survey_liveness=attempt, survey_run_liveness=run,
        proposed_action={
            "verb": "click", "element_id": "e1",
            "survey_attempt_id": attempt.survey_attempt_id,
            "logical_state_id": attempt.logical_state_id,
        },
    )
    gate = asyncio.run(overwatch_node(state.model_dump(), page=None, critic=None))
    assert gate["action_outcome"] == "SURVEY_RUN_LIVENESS_EXHAUSTED"
    recovery = asyncio.run(brain_graph.recovery_node(state))
    assert recovery["next_node"] == "perceive"
    assert recovery["survey_run_liveness"].exhausted is False


def test_fallback_worker_proposes_only_safe_provider_return(caplog):
    caplog.set_level("WARNING", logger="brain_graph")
    provider_home = "https://panel.test/dashboard"
    state = brain_graph.BrainState(
        objective="Complete surveys",
        continuous_survey_mode=True,
        current_url="https://survey-partner.test/question/1",
        survey_home_url=provider_home,
        survey_provider_urls=[provider_home, "https://other-panel.test/dashboard"],
        survey_attempt_id="attempt-1",
        snapshot_revision="snapshot-1",
        survey_liveness={
            "survey_attempt_id": "attempt-1",
            "logical_state_id": "state-1",
            "survey_offer_id": "entered-offer",
            "exhausted": True,
            "exhaustion_reason": "NO_PROGRESS_BUDGET",
        },
    )
    updates = asyncio.run(brain_graph.survey_fallback_worker(state))
    assert updates["proposed_action"]["verb"] == "abandon_survey"
    assert updates["proposed_action"]["url"] == provider_home
    assert updates["proposed_action"]["survey_attempt_id"] == "attempt-1"
    assert "SURVEY_ABANDON_AUTHORIZED" in caplog.text
    assert '"classification":"recovery_options_exhausted"' in caplog.text


def test_model_cannot_abandon_before_authoritative_boundary_evidence():
    controller = _controller()
    attempt, run = _attempt(controller)
    state = brain_graph.BrainState(
        objective="Complete surveys",
        continuous_survey_mode=True,
        current_url="https://survey-partner.test/question/4",
        survey_home_url="https://panel.test/dashboard",
        snapshot_revision="snapshot-4",
        survey_attempt_id=attempt.survey_attempt_id,
        survey_liveness=attempt.model_copy(update={
            "snapshot_revision": "snapshot-4",
            "logical_state_id": "question-4",
        }),
        survey_run_liveness=run,
        proposed_action={
            "verb": "abandon_survey",
            "url": "https://panel.test/dashboard",
            "survey_attempt_id": attempt.survey_attempt_id,
            "logical_state_id": "question-4",
            "snapshot_revision": "snapshot-4",
        },
    )

    updates = asyncio.run(overwatch_node(state.model_dump(), page=None, critic=None))

    assert updates["overwatch_verdict"] == "retry"
    assert updates["action_outcome"] == "SURVEY_ABANDON_NOT_AUTHORIZED"


def test_proposal_cannot_self_authorize_liveness_fallback():
    controller = _controller()
    attempt, run = _attempt(controller)
    state = brain_graph.BrainState(
        objective="Complete surveys",
        continuous_survey_mode=True,
        current_url="https://survey-partner.test/question/4",
        survey_home_url="https://panel.test/dashboard",
        snapshot_revision="snapshot-4",
        survey_attempt_id=attempt.survey_attempt_id,
        survey_liveness=attempt.model_copy(update={
            "snapshot_revision": "snapshot-4",
            "logical_state_id": "question-4",
        }),
        survey_run_liveness=run,
        proposed_action={
            "verb": "abandon_survey",
            "url": "https://panel.test/dashboard",
            "survey_attempt_id": attempt.survey_attempt_id,
            "logical_state_id": "question-4",
            "snapshot_revision": "snapshot-4",
            "liveness_fallback": True,
        },
    )

    updates = asyncio.run(overwatch_node(state.model_dump(), page=None, critic=None))

    assert updates["overwatch_verdict"] == "retry"
    assert updates["action_outcome"] == "SURVEY_ABANDON_NOT_AUTHORIZED"


def test_dashboard_selection_exhaustion_rotates_to_next_provider():
    providers = [
        "https://panel-one.test/dashboard",
        "https://panel-two.test/dashboard",
        "https://panel-three.test/dashboard",
    ]
    state = brain_graph.BrainState(
        objective="Complete surveys",
        continuous_survey_mode=True,
        current_url=providers[1],
        survey_home_url=providers[1],
        survey_provider_urls=providers,
        survey_provider_index=1,
        survey_attempt_id="attempt-1",
        snapshot_revision="snapshot-1",
        survey_liveness={
            "survey_attempt_id": "attempt-1",
            "provider": "panel-two.test",
            "survey_offer_id": "",
            "logical_state_id": "state-1",
            "exhausted": True,
            "exhaustion_reason": "IDENTICAL_ACTION_LOOP",
        },
    )

    updates = asyncio.run(brain_graph.survey_fallback_worker(state))

    assert updates["proposed_action"]["verb"] == "abandon_survey"
    assert updates["proposed_action"]["url"] == providers[2]
    assert updates["survey_boundary_target_url"] == providers[2]
    assert updates["survey_boundary_reason"].startswith("provider_rotated:")


def test_router_node_charges_every_decision_cycle(monkeypatch):
    monkeypatch.setenv("SURVEY_MAX_NO_PROGRESS_CYCLES", "2")
    controller = SurveyLivenessController(SurveyLivenessConfig.from_env())
    attempt, run = _attempt(controller)
    attempt = attempt.model_copy(update={
        "attempt_started_at": time.time(),
        "last_verified_progress_at": time.time(),
        "state_entered_at": time.time(),
    })
    run = run.model_copy(update={"started_at": time.time(), "last_completion_at": time.time()})
    state = brain_graph.BrainState(
        objective="Complete surveys",
        continuous_survey_mode=True,
        survey_attempt_id=attempt.survey_attempt_id,
        survey_liveness=attempt,
        survey_run_liveness=run,
        plan_steps=[],
    )
    first = brain_graph.router_node(state)
    assert first["next_node"] == "interactor"
    state = brain_graph.BrainState.model_validate({**state.model_dump(), **first})
    second = brain_graph.router_node(state)
    assert second["next_node"] == "survey_fallback"
    assert second["survey_liveness"].exhaustion_reason == ExhaustionReason.NO_PROGRESS_BUDGET


def test_third_rollback_exhausts_after_two_recovery_methods(monkeypatch):
    controller = _controller()
    attempt, run = _attempt(controller)
    attempt = attempt.model_copy(update={
        "attempt_started_at": time.time(), "last_verified_progress_at": time.time(),
        "state_entered_at": time.time(), "rollbacks_since_progress": 2,
    })

    async def forbidden_model(*_args, **_kwargs):
        raise AssertionError("rollback must not call a model after liveness exhaustion")

    monkeypatch.setattr(brain_graph, "_INVOKE_FN", forbidden_model)
    state = brain_graph.BrainState(
        objective="Complete surveys",
        continuous_survey_mode=True,
        survey_attempt_id=attempt.survey_attempt_id,
        survey_liveness=attempt,
        survey_run_liveness=run,
        current_url="https://survey.test/q",
        plan_steps=[],
    )
    updates = asyncio.run(brain_graph.rollback_node(state))
    assert updates["next_node"] == "survey_fallback"
    assert updates["survey_liveness"].exhaustion_reason == ExhaustionReason.ROLLBACK_EXHAUSTED


def test_recovery_budget_exhausts_on_second_unchanged_recovery():
    controller = _controller()
    attempt, run = _attempt(controller)
    attempt = attempt.model_copy(update={
        "attempt_started_at": time.time(), "last_verified_progress_at": time.time(),
        "state_entered_at": time.time(),
    })
    state = brain_graph.BrainState(
        objective="Complete surveys",
        continuous_survey_mode=True,
        survey_attempt_id=attempt.survey_attempt_id,
        survey_liveness=attempt,
        survey_run_liveness=run,
    )
    first = asyncio.run(brain_graph.recovery_node(state))
    state = brain_graph.BrainState.model_validate({**state.model_dump(), **first})
    second = asyncio.run(brain_graph.recovery_node(state))
    assert second["next_node"] == "survey_fallback"
    assert second["survey_liveness"].exhaustion_reason == ExhaustionReason.RECOVERY_EXHAUSTED


def test_offer_commit_starts_clean_attempt_with_stable_offer_identity(monkeypatch):
    monkeypatch.setattr(brain_graph, "_PRM_CRITIC", None)
    run = SurveyRunLivenessState(run_id="run-1", started_at=100.0, last_completion_at=100.0)
    state = brain_graph.BrainState(
        objective="Complete surveys",
        run_id="run-1",
        continuous_survey_mode=True,
        survey_home_url="https://panel.test/dashboard",
        current_url="https://panel.test/dashboard",
        proposed_action={
            "verb": "click", "element_id": "e1",
            "target_name": "£1.00 • 10 minutes truncated", "answer_basis": "reward_per_minute",
            "offer_reward": "1.00", "offer_minutes": 10, "offer_currency": "£",
        },
        selector_map={"e1": {"text": "£1.00 • 10 minutes", "kind": "button"}},
        action_outcome="→ OK (navigated)",
        survey_run_liveness=run,
    )
    updates = asyncio.run(brain_graph.commit_node(state))
    expected = survey_offer_fingerprint("panel.test", "£1.00 • 10 minutes")
    assert updates["survey_liveness"].survey_offer_id == expected
    assert updates["survey_attempt_id"] == updates["survey_liveness"].survey_attempt_id
    assert updates["survey_liveness"].no_progress_cycles == 0


def test_failed_dashboard_offer_is_bound_and_quarantined_before_abandon(
    caplog,
):
    caplog.set_level("INFO", logger="brain_graph")
    controller = _controller()
    attempt, run = _attempt(controller, offer="")
    state = brain_graph.BrainState(
        objective="Complete surveys",
        run_id="run-1",
        continuous_survey_mode=True,
        survey_home_url="https://panel.test/dashboard",
        current_url="https://panel.test/dashboard",
        snapshot_revision="snapshot-dashboard",
        survey_attempt_id=attempt.survey_attempt_id,
        survey_liveness=attempt,
        survey_run_liveness=run,
        selector_map={"e1": {"text": "£1.00 • 10 minutes", "kind": "button"}},
    )

    bound = brain_graph._bind_proposal_to_liveness(state, {
        "proposed_action": {
            "verb": "click",
            "element_id": "e1",
            "target_name": "£1.00 • 10 minutes truncated",
            "answer_basis": "reward_per_minute",
        },
    })

    expected_fingerprint = "97c627eadc6df5f60246"
    assert bound["proposed_action"]["survey_stage"] == "offer_selection"
    assert bound["proposed_action"]["survey_offer_fingerprint"] == expected_fingerprint
    assert bound["survey_liveness"].survey_offer_id == expected_fingerprint
    assert bound["survey_run_liveness"].attempted_survey_fingerprints == [
        expected_fingerprint
    ]

    failed_state = brain_graph.BrainState.model_validate({
        **state.model_dump(),
        **bound,
    })
    failed = brain_graph._apply_overwatch_liveness(
        failed_state,
        {
            "overwatch_verdict": "retry",
            "action_outcome": "NO_STATE_CHANGE",
            "total_actions": 1,
        },
        now=101.0,
    )
    assert failed["survey_run_liveness"].failed_offers[0].offer_fingerprint == (
        expected_fingerprint
    )
    assert "SURVEY_OFFER_SELECTION_EVENT" in caplog.text
    assert '"outcome":"offer_selection_no_effect"' in caplog.text
    assert '"offer_suppressed":true' in caplog.text

    async def forbidden_model(*_args, **_kwargs):
        raise AssertionError("failed offer suppression must select the alternate deterministically")

    alternate = asyncio.run(invoke_worker(
        {
            **failed_state.model_dump(mode="json"),
            **{
                key: value.model_dump(mode="json") if hasattr(value, "model_dump") else value
                for key, value in failed.items()
            },
            "selector_map": {
                "e1": {"text": "£1.00 • 10 minutes", "kind": "button"},
                "e2": {"text": "£0.80 • 10 minutes", "kind": "button"},
            },
            "page_text": "Available surveys",
            "plan_steps": [],
        },
        "system",
        [],
        None,
        None,
        forbidden_model,
        vision_chain=[],
    ))
    assert alternate["proposed_action"]["element_id"] == "e2"

    exhausted = controller.exhaust(
        failed["survey_liveness"], ExhaustionReason.NO_PROGRESS_BUDGET, now=102.0
    )
    abandon_state = brain_graph.BrainState.model_validate({
        **failed_state.model_dump(),
        **failed,
        "survey_liveness": exhausted,
        "proposed_action": {
            "verb": "abandon_survey",
            "url": "https://panel.test/dashboard",
            "liveness_fallback": True,
        },
    })
    abandoned = brain_graph._apply_overwatch_liveness(abandon_state, {
        "overwatch_verdict": "pass",
        "action_outcome": "→ OK (provider restored)",
        "history": [{"url": "https://panel.test/dashboard"}],
    }, now=103.0)

    assert abandoned["survey_run_liveness"].failed_offers[0].offer_fingerprint == (
        expected_fingerprint
    )
    assert len(abandoned["survey_run_liveness"].failed_offers) == 1


def test_pre_execution_offer_rejection_does_not_quarantine_valid_card():
    controller = _controller()
    attempt, run = _attempt(controller, offer="")
    state = brain_graph.BrainState(
        objective="Complete surveys",
        run_id="run-1",
        continuous_survey_mode=True,
        survey_home_url="https://panel.test/dashboard",
        current_url="https://panel.test/dashboard",
        snapshot_revision="snapshot-dashboard",
        survey_attempt_id=attempt.survey_attempt_id,
        survey_liveness=attempt,
        survey_run_liveness=run,
        selector_map={"e1": {"text": "£1.00 • 10 minutes", "kind": "button"}},
    )
    bound = brain_graph._bind_proposal_to_liveness(state, {
        "proposed_action": {
            "verb": "click",
            "element_id": "e1",
            "answer_basis": "reward_per_minute",
        },
    })
    bound_state = brain_graph.BrainState.model_validate({
        **state.model_dump(),
        **bound,
    })

    rejected = brain_graph._apply_overwatch_liveness(
        bound_state,
        {
            "overwatch_verdict": "retry",
            "action_outcome": "STALE_SNAPSHOT_REVISION",
        },
        now=101.0,
    )

    assert rejected["survey_run_liveness"].failed_offers == []


def test_verified_dashboard_change_keeps_offer_eligible_while_entry_settles(caplog):
    controller = _controller()
    attempt, run = _attempt(controller, offer="")
    state = brain_graph.BrainState(
        objective="Complete surveys",
        run_id="run-1",
        continuous_survey_mode=True,
        survey_home_url="https://panel.test/dashboard",
        current_url="https://panel.test/dashboard",
        snapshot_revision="snapshot-dashboard",
        survey_attempt_id=attempt.survey_attempt_id,
        survey_liveness=attempt,
        survey_run_liveness=run,
        selector_map={"e1": {"text": "£1.00 • 10 minutes", "kind": "button"}},
    )
    bound = brain_graph._bind_proposal_to_liveness(state, {
        "proposed_action": {
            "verb": "click",
            "element_id": "e1",
            "target_name": "£1.00 • 10 minutes",
            "answer_basis": "reward_per_minute",
        },
    })
    bound_state = brain_graph.BrainState.model_validate({**state.model_dump(), **bound})

    updates = brain_graph._apply_overwatch_liveness(
        bound_state,
        {
            "overwatch_verdict": "pass",
            "action_outcome": "→ OK (DOM changed)",
            "total_actions": 1,
            "history": [{"url": "https://panel.test/dashboard"}],
        },
        now=101.0,
    )

    assert updates["survey_run_liveness"].failed_offers == []
    assert not updates["survey_liveness"].exhausted
    assert '"outcome":"offer_selection_progress_pending"' in caplog.text
    assert '"offer_suppressed":false' in caplog.text


def test_verified_offer_commit_preserves_prebound_attempt_identity(monkeypatch):
    monkeypatch.setattr(brain_graph, "_PRM_CRITIC", None)
    controller = _controller()
    attempt, run = _attempt(controller, offer="")
    state = brain_graph.BrainState(
        objective="Complete surveys",
        run_id="run-1",
        continuous_survey_mode=True,
        survey_home_url="https://panel.test/dashboard",
        current_url="https://panel.test/dashboard",
        snapshot_revision="snapshot-dashboard",
        survey_attempt_id=attempt.survey_attempt_id,
        survey_liveness=attempt,
        survey_run_liveness=run,
        selector_map={"e1": {"text": "£1.00 • 10 minutes", "kind": "button"}},
    )
    bound = brain_graph._bind_proposal_to_liveness(state, {
        "proposed_action": {
            "verb": "click",
            "element_id": "e1",
            "target_name": "£1.00 • 10 minutes",
            "answer_basis": "reward_per_minute",
            "offer_reward": "1.00",
            "offer_minutes": 10,
            "offer_currency": "£",
        },
    })
    committed_state = brain_graph.BrainState.model_validate({
        **state.model_dump(),
        **bound,
        "action_outcome": "→ OK (navigated)",
    })

    committed = asyncio.run(brain_graph.commit_node(committed_state))

    assert committed["survey_attempt_id"] == attempt.survey_attempt_id
    assert committed["survey_liveness"].survey_offer_id == "97c627eadc6df5f60246"
    assert committed["survey_run_liveness"].attempts_started == 1


def test_overwatch_liveness_second_hold_preserves_attempt_for_new_tactic():
    controller = _controller()
    attempt, run = _attempt(controller)
    attempt = attempt.model_copy(update={
        "attempt_started_at": time.time(), "last_verified_progress_at": time.time(),
        "state_entered_at": time.time(),
    })
    base = brain_graph.BrainState(
        objective="Complete surveys", continuous_survey_mode=True,
        survey_home_url="https://panel.test/dashboard",
        survey_attempt_id=attempt.survey_attempt_id,
        survey_liveness=attempt, survey_run_liveness=run,
        snapshot_revision="snapshot-a",
        proposed_action={
            "verb": "wait", "survey_gate_hold": True,
            "held_action_identity": "snapshot-a|click|e1",
        },
    )
    first = brain_graph._apply_overwatch_liveness(
        base, {"overwatch_verdict": "retry", "action_outcome": "SURVEY_GATE_HOLD"},
        now=time.time(),
    )
    state = brain_graph.BrainState.model_validate({**base.model_dump(), **first})
    second = brain_graph._apply_overwatch_liveness(
        state, {"overwatch_verdict": "retry", "action_outcome": "SURVEY_GATE_HOLD"},
        now=time.time(),
    )
    assert not second["survey_liveness"].exhausted
    assert second["survey_liveness"].exhaustion_reason is None
    routed = verdict_router({**state.model_dump(), **second})
    assert routed == "retry"


def test_verified_fallback_suppresses_offer_and_records_provider_boundary():
    controller = _controller()
    failed_fp = survey_offer_fingerprint("panel.test", "£1.00 • 10 minutes")
    attempt, run = _attempt(controller, offer=failed_fp)
    attempt = controller.exhaust(attempt, ExhaustionReason.NO_PROGRESS_BUDGET, now=110.0)
    state = brain_graph.BrainState(
        objective="Complete surveys", continuous_survey_mode=True,
        survey_home_url="https://panel.test/dashboard",
        survey_attempt_id=attempt.survey_attempt_id,
        survey_liveness=attempt, survey_run_liveness=run,
        proposed_action={
            "verb": "abandon_survey", "url": "https://panel.test/dashboard",
            "liveness_fallback": True,
        },
    )
    updates = brain_graph._apply_overwatch_liveness(state, {
        "overwatch_verdict": "pass",
        "action_outcome": "→ OK (survey closed; provider restored)",
        "history": [{"url": "https://panel.test/dashboard"}],
    }, now=111.0)
    assert updates["survey_liveness"].provider_boundary_verified
    assert updates["survey_liveness"].abandoned
    assert updates["survey_run_liveness"].failed_offers[0].offer_fingerprint == failed_fp


def test_verified_fallback_commit_retires_exhausted_attempt_once():
    controller = _controller()
    attempt, run = _attempt(controller)
    attempt = controller.exhaust(attempt, ExhaustionReason.NO_PROGRESS_BUDGET, now=110.0)
    state = brain_graph.BrainState(
        objective="Complete surveys", continuous_survey_mode=True,
        survey_home_url="https://panel.test/dashboard",
        survey_attempt_id=attempt.survey_attempt_id,
        survey_liveness=attempt, survey_run_liveness=run,
        proposed_action={
            "verb": "abandon_survey", "url": "https://panel.test/dashboard",
            "survey_boundary_reason": "SURVEY_ATTEMPT_EXHAUSTED:NO_PROGRESS_BUDGET",
            "liveness_fallback": True,
        },
    )
    fallback = brain_graph._apply_overwatch_liveness(state, {
        "overwatch_verdict": "pass",
        "action_outcome": "→ OK (survey closed; provider restored)",
        "history": [{"url": "https://panel.test/dashboard"}],
    }, now=111.0)
    committed_state = brain_graph.BrainState.model_validate({
        **state.model_dump(),
        **fallback,
    })
    committed = asyncio.run(brain_graph.commit_node(committed_state))
    assert committed["survey_attempt_id"] == ""
    assert committed["survey_liveness"].survey_attempt_id == ""
    assert committed["survey_run_liveness"].provider_return_count == 1


def test_verified_ordinary_provider_return_updates_run_liveness_without_suppression():
    controller = _controller()
    attempt, run = _attempt(controller)
    state = brain_graph.BrainState(
        objective="Complete surveys", continuous_survey_mode=True,
        survey_home_url="https://panel.test/dashboard",
        survey_attempt_id=attempt.survey_attempt_id,
        survey_liveness=attempt, survey_run_liveness=run,
        snapshot_revision="snapshot-a",
        proposed_action={
            "verb": "abandon_survey",
            "url": "https://panel.test/dashboard",
            "survey_attempt_id": attempt.survey_attempt_id,
            "logical_state_id": attempt.logical_state_id,
            "snapshot_revision": "snapshot-a",
        },
    )
    updates = brain_graph._apply_overwatch_liveness(state, {
        "overwatch_verdict": "pass",
        "action_outcome": "→ OK (survey abandoned; returned to provider)",
        "history": [{"url": "https://panel.test/dashboard"}],
    }, now=110.0)
    assert updates["survey_run_liveness"].provider_return_count == 1
    assert updates["survey_liveness"].provider_boundary_verified
    assert updates["survey_run_liveness"].failed_offers == []
    assert not controller.diagnostic(
        updates["survey_liveness"], updates["survey_run_liveness"]
    )["failed_offer_suppressed"]


def test_unverified_provider_boundary_terminates_run_without_recovery_loop():
    controller = _controller()
    attempt, run = _attempt(controller)
    attempt = controller.exhaust(attempt, ExhaustionReason.HARD_LIVENESS_BREAKER, now=110.0)
    state = brain_graph.BrainState(
        objective="Complete surveys", continuous_survey_mode=True,
        survey_home_url="https://panel.test/dashboard",
        survey_attempt_id=attempt.survey_attempt_id,
        survey_liveness=attempt, survey_run_liveness=run,
        proposed_action={
            "verb": "abandon_survey", "url": "https://panel.test/dashboard",
            "liveness_fallback": True,
        },
    )
    updates = brain_graph._apply_overwatch_liveness(state, {
        "overwatch_verdict": "retry", "action_outcome": "ABANDON FAILED",
    }, now=111.0)
    assert updates["overwatch_verdict"] == "escalate"
    assert updates["survey_run_liveness"].exhausted


def test_suppressed_offer_fast_path_selects_next_without_model_call():
    controller = _controller()
    failed_fp = survey_offer_fingerprint("qmee.com", "£1.00 • 10 minutes")
    failed_attempt, run = _attempt(controller, offer=failed_fp)
    failed_attempt.provider = "qmee.com"
    failed_attempt = controller.exhaust(
        failed_attempt, ExhaustionReason.NO_PROGRESS_BUDGET, now=110.0
    )
    _failed_attempt, run = controller.abandon_attempt(failed_attempt, run, now=111.0)
    fresh, run = controller.start_attempt(
        run, provider="qmee.com", offer_fingerprint="", now=time.time()
    )
    fresh = controller.observe_state(
        fresh, "qmee|dashboard", now=time.time(), snapshot_revision="snapshot-dashboard"
    )

    async def forbidden_model(*_args, **_kwargs):
        raise AssertionError("deterministic offer suppression must precede model invocation")

    updates = asyncio.run(invoke_worker(
        {
            "objective": "Complete surveys",
            "run_id": "run-1",
            "continuous_survey_mode": True,
            "current_url": "https://www.qmee.com/en-gb/surveys",
            "survey_home_url": "https://www.qmee.com/en-gb/surveys",
            "survey_attempt_id": fresh.survey_attempt_id,
            "survey_liveness": fresh.model_dump(mode="json"),
            "survey_run_liveness": run.model_dump(mode="json"),
            "selector_map": {
                "e1": {"text": "£1.00 • 10 minutes", "kind": "button"},
                "e2": {"text": "£0.80 • 10 minutes", "kind": "button"},
            },
            "page_text": "Available surveys",
            "snapshot_revision": "snapshot-dashboard",
            "plan_steps": [],
        },
        "system",
        [],
        None,
        None,
        forbidden_model,
        vision_chain=[],
    ))
    assert updates["proposed_action"]["element_id"] == "e2"
    assert updates["proposed_action"]["answer_basis"] == "reward_per_minute"


def test_missing_native_controls_hold_without_text_or_vision_model_call():
    controller = _controller()
    attempt, run = _attempt(controller)
    attempt = attempt.model_copy(update={
        "attempt_started_at": time.time(), "last_verified_progress_at": time.time(),
        "state_entered_at": time.time(),
    })

    async def forbidden_model(*_args, **_kwargs):
        raise AssertionError("deterministic missing-controls evidence forbids a model call")

    updates = asyncio.run(invoke_worker(
        {
            "objective": "Complete surveys",
            "run_id": "run-1",
            "continuous_survey_mode": True,
            "current_url": "https://survey.test/question",
            "survey_home_url": "https://www.qmee.com/en-gb/surveys",
            "survey_attempt_id": attempt.survey_attempt_id,
            "survey_liveness": attempt.model_dump(mode="json"),
            "survey_run_liveness": run.model_dump(mode="json"),
            "selector_map": {"e1": {"text": "Next", "kind": "button"}},
            "page_text": "Question 4: What is your age? Please select the answer.",
            "snapshot_revision": "snapshot-a",
            "plan_steps": [],
        },
        "system",
        [],
        None,
        None,
        forbidden_model,
        vision_chain=[],
    ))
    assert updates["proposed_action"]["survey_gate_hold"] is True
    assert "survey_liveness" not in updates
    assert attempt.text_calls_since_progress == 0
    assert attempt.vision_calls_since_progress == 0


def test_run_exhaustion_blocks_worker_model_call():
    controller = _controller()
    attempt, run = _attempt(controller)
    run.exhausted = True
    run.exhaustion_reason = ExhaustionReason.RUN_LIVENESS_EXHAUSTED

    async def forbidden_model(*_args, **_kwargs):
        raise AssertionError("run liveness exhaustion must block model invocation")

    updates = asyncio.run(invoke_worker(
        {
            "objective": "Complete surveys",
            "run_id": "run-1",
            "continuous_survey_mode": True,
            "current_url": "https://survey.test/question",
            "survey_home_url": "https://panel.test/dashboard",
            "survey_attempt_id": attempt.survey_attempt_id,
            "survey_liveness": attempt.model_dump(mode="json"),
            "survey_run_liveness": run.model_dump(mode="json"),
            "selector_map": {},
            "page_text": "An ambiguous survey question",
            "snapshot_revision": "snapshot-a",
            "plan_steps": [],
        },
        "system", [], None, None, forbidden_model, vision_chain=[],
    ))
    assert updates["proposed_action"] is None
    assert updates["survey_run_liveness"].exhausted


def test_unauthenticated_single_provider_terminates_without_dashboard_refresh(caplog):
    state = brain_graph.BrainState(
        objective="Complete a Qmee survey",
        run_id="run-1",
        continuous_survey_mode=True,
        survey_home_url="https://www.qmee.com/en-gb/surveys",
        survey_provider_urls=["https://www.qmee.com/en-gb/surveys"],
        survey_run_liveness={
            "run_id": "run-1", "started_at": 100.0, "last_completion_at": 100.0,
        },
    )
    updates = brain_graph._survey_provider_authentication_updates(
        state,
        current_url="https://www.qmee.com/en-gb/login?next=/en-gb/surveys",
        has_login_form=True,
    )
    assert updates["survey_run_liveness"].exhausted
    assert (
        updates["survey_run_liveness"].exhaustion_reason
        == ExhaustionReason.PROVIDER_AUTHENTICATION_REQUIRED
    )
    assert updates["next_node"] == "finalize"
    assert not updates.get("survey_abandon_required", False)
    assert "SURVEY_PROVIDER_AUTH_EVENT" in caplog.text
    assert "TERMINATE_AUTHENTICATION_REQUIRED" in caplog.text
    assert "next=/en-gb/surveys" not in caplog.text


def test_unauthenticated_provider_rotates_once_when_an_alternative_exists():
    state = brain_graph.BrainState(
        objective="Complete surveys",
        run_id="run-1",
        continuous_survey_mode=True,
        survey_home_url="https://www.qmee.com/en-gb/surveys",
        survey_provider_urls=[
            "https://www.qmee.com/en-gb/surveys",
            "https://surveys.example/dashboard",
        ],
        survey_provider_index=0,
    )
    updates = brain_graph._survey_provider_authentication_updates(
        state,
        current_url="https://www.qmee.com/en-gb/login",
        has_login_form=True,
    )
    assert not updates["survey_run_liveness"].exhausted
    assert updates["survey_abandon_required"]
    assert updates["survey_boundary_reason"] == "provider_rotated:authentication_required"
    assert updates["survey_boundary_target_url"] == "https://surveys.example/dashboard"


def test_auth_failure_uses_provider_learning_to_avoid_immediate_failed_provider(monkeypatch):
    monkeypatch.setattr(
        "agent_first_browse.survey.outcomes.choose_survey_provider_index",
        lambda *_args, **_kwargs: 0,
    )
    providers = [
        "https://www.qmee.com/en-gb/surveys",
        "https://www.surveystreak.com/?page=dashboard",
        "https://surveys.gobranded.com/members",
    ]
    state = brain_graph.BrainState(
        objective="Complete surveys",
        run_id="run-1",
        continuous_survey_mode=True,
        survey_home_url=providers[1],
        survey_provider_urls=providers,
        survey_provider_index=1,
    )

    updates = brain_graph._survey_provider_authentication_updates(
        state,
        current_url="https://www.surveystreak.com/?page=dashboard",
        has_login_form=True,
    )

    assert updates["survey_boundary_target_url"] == providers[0]


def test_auth_failure_is_recorded_and_excluded_from_future_provider_rotation():
    providers = [
        "https://www.surveystreak.com/?page=dashboard",
        "https://www.paidwork.com/earn/filling-out/bitlabs",
    ]
    state = brain_graph.BrainState(
        objective="Go to surveystreak and complete a survey",
        run_id="run-auth-cycle",
        continuous_survey_mode=True,
        survey_home_url=providers[0],
        survey_provider_urls=providers,
        survey_provider_index=0,
    )

    updates = brain_graph._survey_provider_authentication_updates(
        state,
        current_url="https://www.surveystreak.com/?page=dashboard",
        has_login_form=True,
    )

    assert updates["survey_provider_auth_failures"] == ["surveystreak.com"]
    assert updates["survey_boundary_target_url"] == providers[1]


def test_available_dashboard_offers_override_a_standalone_sign_in_signal():
    state = brain_graph.BrainState(
        objective="Go to surveystreak and complete a survey",
        run_id="run-offers-visible",
        continuous_survey_mode=True,
        survey_home_url="https://www.surveystreak.com/?page=dashboard",
        survey_provider_urls=[
            "https://www.surveystreak.com/?page=dashboard",
            "https://www.paidwork.com/earn/filling-out/bitlabs",
        ],
    )

    assert brain_graph._survey_provider_authentication_updates(
        state,
        current_url="https://www.surveystreak.com/?page=dashboard",
        has_login_form=True,
        has_survey_offers=True,
    ) == {}


def test_auth_cycle_stops_after_each_provider_has_failed_authentication():
    providers = [
        "https://www.surveystreak.com/?page=dashboard",
        "https://www.paidwork.com/earn/filling-out/bitlabs",
    ]
    state = brain_graph.BrainState(
        objective="Go to surveystreak and complete a survey",
        run_id="run-auth-cycle",
        continuous_survey_mode=True,
        survey_home_url=providers[1],
        survey_provider_urls=providers,
        survey_provider_index=1,
        survey_provider_auth_failures=["surveystreak.com"],
    )

    updates = brain_graph._survey_provider_authentication_updates(
        state,
        current_url="https://www.paidwork.com/sign-in?next=surveys",
        has_login_form=True,
    )

    assert updates["survey_provider_auth_failures"] == [
        "surveystreak.com",
        "paidwork.com",
    ]
    assert updates["next_node"] == "finalize"
    assert not updates.get("survey_abandon_required", False)
