"""Propose transitions for configured interview rules from classified answers."""

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class ScreenCheck:
    item_id: str
    required_answer: str
    observed_answer: str | None


@dataclass(frozen=True)
class BranchContext:
    guide_id: str
    guide_version: str
    rule_id: str
    source_page: int | None
    checks: tuple[ScreenCheck, ...]
    on_match: str | None
    on_mismatch: str | None


@dataclass(frozen=True)
class BranchProposal:
    rule_id: str
    condition_met: bool

    def applies_to(self, context: BranchContext) -> bool:
        return self.rule_id == context.rule_id and type(self.condition_met) is bool


class BranchAdvisor(Protocol):
    def propose(self, context: BranchContext) -> BranchProposal | None:
        """Return a proposal for this rule, or abstain."""
        ...


class DiagnosisAgent:
    """Evaluate one guide rule using answers already classified in this session."""

    def propose(self, context: BranchContext) -> BranchProposal:
        return BranchProposal(
            context.rule_id,
            bool(context.checks)
            and all(check.observed_answer == check.required_answer for check in context.checks),
        )
