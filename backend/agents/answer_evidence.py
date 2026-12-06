"""Conservative relevance checks for structured episode follow-ups."""
import re

_TIME = re.compile(
    r"\b(?:vor (?:etwa |ungefähr )?\w+(?:\s+und\s+\w+)? (?:tag(?:en)?|woche(?:n)?|monat(?:en)?|jahr(?:en)?)"
    r"|(?:letzten?|diesen?|kommenden?) (?:montag|dienstag|mittwoch|donnerstag|freitag|samstag|sonntag|monat)"
    r"|(?:letzte[rn]?|diese[rn]?) (?:woche|jahr)"
    r"|(?:\d{1,2}\.\s+)?(?:januar|februar|märz|april|mai|juni|juli|august|september|oktober|november|dezember)(?:\s+\d{4})?"
    r"|(?:montag|dienstag|mittwoch|donnerstag|freitag|samstag|sonntag)"
    r"|heute|gestern|vorgestern|weihnachten|neujahr|ostern|(?:20|19)\d{2})\b"
    r"|\b\d{1,2}[./]\d{1,2}(?:[./]\d{2,4})?\b",
    re.IGNORECASE,
)
_START = re.compile(r"\b(?:begann|beginn|angefangen|anfing|ging los|seit|gestartet)\b", re.IGNORECASE)
_END = re.compile(r"\b(?:endete|ende|vorbei|aufgehört|hörte auf|abgeklungen|besser wurde)\b", re.IGNORECASE)
_ONGOING = re.compile(r"\b(?:bis heute|hält (?:noch )?an|dauert (?:noch )?an|ist noch nicht vorbei|immer noch)\b",
                      re.IGNORECASE)
_RANGE = re.compile(r"\b(?:von|vom)\b(.+?)\bbis\b(.+)", re.IGNORECASE | re.DOTALL)
_COMPARISON = re.compile(
    r"\b(?:anders|unverändert|unterschied\w*|verändert|veränderung|normalerweise|üblich\w*"
    r"|gewohnt\w*|sonst|wie immer|statt|zum vergleich|im vergleich|gegensatz)\b",
    re.IGNORECASE,
)
_AFFIRM_OR_DENY = re.compile(r"^\s*(?:ja|nein)\b", re.IGNORECASE)
_DATE_CLARIFICATION = "Ein ungefährer Beginn und ein ungefähres Ende reichen aus. Sie können auch sagen, dass die Phase noch andauert."
_BASELINE_CLARIFICATION = "Es geht um den Vergleich mit Ihrem üblichen Befinden oder Verhalten."


def _has_episode_bounds(text: str) -> bool:
    time_mentions = list(_TIME.finditer(text))
    if not time_mentions:
        return False
    if _ONGOING.search(text):
        return True
    if len(time_mentions) < 2:
        return False
    if _START.search(text) and _END.search(text):
        return True
    if span := _RANGE.search(text):
        return bool(_TIME.search(span[1]) and _TIME.search(span[2]))
    # Short answers can give a range without an explicit “von”.
    between = text[time_mentions[0].end():time_mentions[-1].start()]
    return bool(re.fullmatch(r"\s*(?:bis(?: zum)?|und|[–-])\s*", between, re.IGNORECASE))


def missing_episode_evidence(item: dict, answers: list[str]) -> tuple[str, str] | None:
    """Return a reason and a short clarification when an advancing answer lacks a required detail."""
    if item.get("date_range_from") and not _has_episode_bounds(" ".join(answers)):
        return "missing_episode_bounds", _DATE_CLARIFICATION
    latest = answers[-1] if answers else ""
    if (item.get("compares_with_baseline") and _TIME.search(latest)
            and not (_COMPARISON.search(latest) or _AFFIRM_OR_DENY.search(latest))):
        return "timeline_without_baseline_comparison", _BASELINE_CLARIFICATION
    return None
