
"""
NAVIGATION AGENT
================
Deterministic interview navigation.

The agent proposes an action. The Orchestrator validates and executes it.
Interaction limits are tracked per item by the Orchestrator.

Policy:
- A participant who does not understand the question receives another
  explanation/rephrasing; this intent alone never causes an automatic skip.
- Off-topic or unclear replies get one redirect; a second unsuccessful
  attempt skips the item.
- Cannot-answer replies get one gentle follow-up; a second one skips,
  unless the guide says to move on immediately.
- A refusal gets one non-pressuring offer to help or skip; a second refusal
  skips. An explicit skip command should still be honoured immediately
  by the Orchestrator.
- Sufficient answers advance normally.
"""
from typing import Literal

from pydantic import BaseModel

NavigationAction = Literal["advance", "branch", "clarify", "rephrase", "skip"]
SkipReason = Literal["refused", "cannot_answer", "unresolved"]
ClarifyMode = Literal["clarify", "gentle", "redirect", "rephrase"]


class NavigationDecision(BaseModel):
    """A proposed next action plus the rule that produced it."""

    action: NavigationAction
    reason: str
    next_step: str | None = None
    skip_reason: SkipReason | None = None
    question_mode: ClarifyMode | None = None





def decide_next_action(
    intent: str,
    sufficiency: str,
    clarification_count: int,
    max_clarifications: int,
    next_step: str | None = None,
) -> NavigationDecision:
    """Propose the next action using the configured follow-up budget."""

    valid_intents = {
        "answer",
        "clarification_request",
        "cannot_answer",
        "refusal",
        "off_topic",
        "unclear",
    }
    valid_sufficiency = {"sufficient", "ambiguous", "insufficient"}

    if intent not in valid_intents:
        raise ValueError(f"Unknown intent: {intent!r}")

    if sufficiency not in valid_sufficiency:
        raise ValueError(f"Unknown sufficiency: {sufficiency!r}")

    # Sufficient answers always advance.
    if intent == "answer" and sufficiency == "sufficient":
        return NavigationDecision(
            action="advance",
            next_step=next_step,
            reason="Enough information to assess the item.",
        )

    # Explicit refusal is handled independently of the clarification budget.
    if intent == "refusal":
        return NavigationDecision(
            action="skip",
            skip_reason="refused",
            reason="Participant explicitly declined to answer.",
        )

    # No follow-up is allowed when the configured budget is exhausted.
    if intent == "clarification_request":
        return NavigationDecision(
            action="rephrase",
            question_mode="rephrase",
            reason="Participant requests an explanation or reformulation.",
        )

    # Allow one clarification for an ambiguous/incomplete answer, even when
    # the configured legacy budget is zero. If it is still unresolved after
    # that clarification, skip it. Other intents use their configured limit.
    followup_limit = (
        max(max_clarifications, 1)
        if intent == "answer" and sufficiency in ("ambiguous", "insufficient")
        else max_clarifications
    )

    if clarification_count >= followup_limit:
        skip_reason = (
            "cannot_answer"
            if intent == "cannot_answer"
            else "unresolved"
        )
        return NavigationDecision(
            action="skip",
            skip_reason=skip_reason,
            reason="The configured follow-up budget has been exhausted.",
        )

    if intent == "cannot_answer":
        return NavigationDecision(
            action="clarify",
            question_mode="gentle",
            reason="Offer one non-pressuring opportunity to answer.",
        )

    if intent in ("off_topic", "unclear"):
        return NavigationDecision(
            action="clarify",
            question_mode="redirect",
            reason="Bring the participant back to the current item.",
        )

    return NavigationDecision(
        action="clarify",
        question_mode="clarify",
        reason=f"Answer is {sufficiency}; ask about the missing information.",
    )
