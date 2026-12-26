import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

import agents.interview_orchestrator as orchestrator
from agents.navigation_agent import NavigationDecision
from backend.agents.diagnosis_agent import BranchProposal
from interview_guide import InterviewGuide


def reach_first_gate(guide, recorder, llm, last_answer="Nein"):
    for answer in ("Nein", "Nein"):
        outcome = orchestrator.handle_turn(llm, guide, recorder, answer)
        assert outcome.trace["branches"] == []
    return orchestrator.handle_turn(llm, guide, recorder, last_answer)


def test_diagnosis_agent_resolves_only_the_configured_rule_once(monkeypatch):
    guide = InterviewGuide(str(Path(__file__).parent / "fixtures" / "diamond_v11.yaml"))
    original = guide._diagnosis_agent.propose
    suggest = MagicMock(wraps=original)
    monkeypatch.setattr(guide._diagnosis_agent, "propose", suggest)
    recorder = MagicMock()
    llm = MagicMock()

    outcome = reach_first_gate(guide, recorder, llm)

    suggest.assert_called_once()
    assert llm.mock_calls == []
    assert guide.current_question()["id"] == "D_LOW_MOOD"
    branch, = outcome.trace["branches"]
    assert branch["gate_met"] is True
    assert branch["routed_to"] == "D_LOW_MOOD"
    assert branch["branch"]["rule_id"] == "M_LIFETIME_GATE"
    assert branch["branch"]["origin"] == "project_yaml"
    assert all(check["observed_answer"] == "nein" for check in branch["branch"]["checks"])
    assert recorder.record_navigation.call_args.kwargs["executed_next_item_id"] == "D_LOW_MOOD"


@pytest.mark.parametrize("proposal, expected", [
    (BranchProposal("M_LIFETIME_GATE", True), "agreed"),
    (BranchProposal("M_LIFETIME_GATE", False), "differed"),
    (BranchProposal("D_CURRENT_GATE", True), "invalid"),
    (BranchProposal("M_LIFETIME_GATE", "nein"), "invalid"),
    (None, "abstained"),
    (RuntimeError("simulated adapter failure"), "error"),
])
def test_comparison_adapter_cannot_change_the_interview(proposal, expected):
    shadow = MagicMock()
    if isinstance(proposal, Exception):
        shadow.propose.side_effect = proposal
    else:
        shadow.propose.return_value = proposal
    guide = InterviewGuide(str(Path(__file__).parent / "fixtures" / "diamond_v11.yaml"), shadow_branch_agent=shadow)

    outcome = reach_first_gate(guide, MagicMock(), MagicMock())

    assert guide.current_question()["id"] == "D_LOW_MOOD"
    assert outcome.trace["branches"][0]["branch"]["comparison"]["status"] == expected
    shadow.propose.assert_called_once()
    context = shadow.propose.call_args.args[0]
    assert context.guide_version == guide.guide_version
    assert context.rule_id == "M_LIFETIME_GATE"
    assert context.on_match == "D_LOW_MOOD"
    assert [check.item_id for check in context.checks] == ["M_ELEVATED", "M_EXPANSIVE", "M_IRRITABLE"]


def test_refusal_is_recorded_as_missing_data_for_the_rule():
    guide = InterviewGuide(str(Path(__file__).parent / "fixtures" / "diamond_v11.yaml"))

    outcome = reach_first_gate(guide, MagicMock(), MagicMock(), "überspringen")

    assert guide.current_question()["id"] == "M_IRRITABLE_CURRENT"
    branch, = outcome.trace["branches"]
    assert branch["gate_met"] is False
    assert branch["branch"]["checks"][-1]["observed_answer"] is None


def test_existing_question_id_cannot_bypass_a_guide_rule(monkeypatch):
    guide = InterviewGuide(str(Path(__file__).parent / "fixtures" / "diamond_v11.yaml"))
    recorder = MagicMock()
    monkeypatch.setattr(
        orchestrator,
        "decide_next_action",
        lambda **_: NavigationDecision(action="branch", reason="simulated invalid jump", next_step="D_LOW_MOOD"),
    )

    orchestrator.handle_turn(MagicMock(), guide, recorder, "Nein")

    assert guide.current_question()["id"] == "M_ELEVATED"
    recorder.record_navigation.assert_not_called()
    assert "configured interview guide rule" in recorder.log_system_event.call_args.args[-1]

def test_trace_separates_proposed_navigation_from_guide_executed_route(monkeypatch):
    guide = InterviewGuide(
        str(Path(__file__).parent / "fixtures" / "diamond_v11.yaml")
    )
    recorder = MagicMock()

    # Simulate the Navigation Agent proposing a destination that bypasses
    # the guide's configured item order.
    monkeypatch.setattr(
        orchestrator,
        "decide_next_action",
        lambda **_: NavigationDecision(
            action="advance",
            reason="Simulated incorrect destination.",
            next_step="D_LOW_MOOD",
        ),
    )

    outcome = orchestrator.handle_turn(
        MagicMock(),
        guide,
        recorder,
        "Ja",
    )

    assert outcome.trace["proposed"]["next_step"] == "D_LOW_MOOD"
    assert outcome.trace["executed"]["next_step"] == "M_EXPANSIVE"
    assert guide.current_question()["id"] == "M_EXPANSIVE"
    assert (
        recorder.record_navigation.call_args.kwargs["executed_next_item_id"]
        == "M_EXPANSIVE"
    )