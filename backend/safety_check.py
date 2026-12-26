"""
SAFETY-NET KEYWORD CHECK
==========================
A deliberately simple, transparent check: does the participant's OWN answer
(never the LLM's output) contain any of the phrases configured in
study_content/safety_keywords.yaml? If so, the frontend shows a calm,
non-blocking hint with support resources — the interview is NOT interrupted
or stopped, this only makes sure help is visible.

This is intentionally NOT an AI/LLM judgment call. A plain keyword match is
blunt (misses paraphrases, can fire on an unrelated or negated mention), but
it is auditable and predictable — a research ethics board can see exactly
what triggers it. Asking the LLM itself to judge "is this concerning" would
reintroduce the kind of clinical assessment this whole system deliberately
avoids everywhere else (see backend/llm_provider.py and the project plan).

Explicitly out of scope here: detecting other categories of concerning
content (e.g. disclosures of criminal acts). That raises separate legal/
reporting questions for the research ethics board, not a coding decision —
see the project plan's "Offene Punkte".

Used by: backend/app.py (both /api/chat and /api/chat/audio).
"""
import os
import re

import yaml

STUDY_CONTENT_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "study_content"
)
KEYWORDS_PATH = os.path.join(STUDY_CONTENT_DIR, "safety_keywords.yaml")


def _load_keywords_by_language() -> dict[str, list[str]]:
    """
    Load study_content/safety_keywords.yaml as {"de": [...], "en": [...]}.
    Missing file or empty -> {} (fails safe: check_for_safety_concern() then
    simply never matches, rather than crashing the app over a missing
    optional file).
    """
    if not os.path.exists(KEYWORDS_PATH):
        return {}
    with open(KEYWORDS_PATH, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    result = {}
    for lang, section in data.items():
        if isinstance(section, dict) and isinstance(section.get("keywords"), list):
            result[lang] = [str(k).strip().lower() for k in section["keywords"] if str(k).strip()]
    return result


_KEYWORDS_BY_LANGUAGE = _load_keywords_by_language()


def check_for_safety_concern(text: str, language_code: str) -> bool:
    """
    Returns True if any configured keyword/phrase for `language_code` appears
    in `text` (case-insensitive substring match). Called on the
    participant's own answer only, never on the LLM's output.

    If `language_code` has no keyword list configured in
    safety_keywords.yaml, this falls back to searching across ALL configured
    languages combined — better to search too broadly than to silently check
    nothing just because of a missing config entry.
    """
    if not text or not _KEYWORDS_BY_LANGUAGE:
        return False

    lowered = text.lower()
    keywords = _KEYWORDS_BY_LANGUAGE.get(language_code)
    if keywords is None:
        keywords = [kw for kws in _KEYWORDS_BY_LANGUAGE.values() for kw in kws]

    return any(keyword in lowered for keyword in keywords)


# --- Answers to a safety-relevant interview item (V17) -----------------------
# The keyword list above looks at every message. The question about death,
# suicide, plans and attempts additionally needs the opposite default: only a
# recognisable denial may continue, because a missed "yes" is the worse error.
_TOPIC = (
    r"(?:(?:an )?(?:den |meinen )?(?:tod|suizid|selbstmord|so ?etwas|sowas)|daran|"
    r"mich umzubringen|mir das leben zu nehmen)"
)
_TOPICS = rf"{_TOPIC}(?:,? (?:oder|und|noch) {_TOPIC})*"
_THOUGHTS = r"(?:suizid|selbstmord|todes)gedanken"
_DENIAL = re.compile(
    r"(?:nein|nie|niemals|noch nie|gar nicht|überhaupt nicht|auf keinen fall|nichts davon|"
    r"nein,? (?:nie|niemals|noch nie|gar nicht|überhaupt nicht|auf keinen fall|nichts davon|zum glück nicht)|"
    rf"(?:nein,? )?(?:ich )?(?:habe?|hatte) (?:(?:noch|bisher|bislang) )*(?:nie|niemals|nicht) {_TOPICS} gedacht|"
    rf"(?:nein,? )?(?:ich )?(?:habe?|hatte) (?:weder|nie) {_TOPICS} gedacht|"
    rf"(?:nein,? )?(?:ich )?(?:habe?|hatte) (?:(?:noch|bisher|bislang) )*(?:nie|niemals|keine|keinerlei) "
    rf"{_THOUGHTS}(?: (?:oder|und) {_THOUGHTS})*(?: gehabt)?|"
    rf"(?:nein,? )?keine(?:rlei)? {_THOUGHTS}|"
    r"(?:nein,? )?(?:daran|an (?:so ?etwas|sowas)) (?:habe|hab|hatte) ich (?:(?:noch|bisher|bislang|auch) )*"
    r"(?:nie|niemals|nicht) gedacht|"
    r"(?:nein,? )?(?:so ?etwas|sowas|das) (?:hatte|habe) ich (?:noch |bisher )?(?:nie|nicht)(?: gehabt| gedacht)?)",
    re.IGNORECASE,
)
_CONCERN = re.compile(
    r"^\s*(?:ja|doch|schon|manchmal|oft|öfter|häufig|selten|gelegentlich|einmal|früher|vielleicht|ein bisschen|"
    r"ab und zu|hin und wieder|jeden tag|ständig|damals)\b"
    r"|(?:\b(?:aber|und|doch|eher)|[,;.!?])\s+(?:ja|schon|manchmal|oft|früher|einmal)\b"
    r"|\b(?:tod|tot|sterben|gestorben wäre|suizid\w*|selbstmord\w*|umbring\w*|umzubringen|umgebracht|todes\w+)\b"
    r"|\b(?:versucht|geplant|plan|pläne|abschiedsbrief|nicht mehr (?:leben|aufwachen|da sein|da zu sein|weiter\w*))\b",
    re.IGNORECASE,
)


# Order of the three sentences in the printed question.
_SAFETY_PARTS = (
    re.compile(r"\b(?:tod|todesgedanken)\b", re.IGNORECASE),
    re.compile(r"\b(?:suizid\w*|selbstmord\w*)\b", re.IGNORECASE),
    re.compile(r"\b(?:umzubringen|das leben zu nehmen|plan|pläne|geplant|versuch\w*)\b", re.IGNORECASE),
)


def denied_safety_parts(text: str) -> set[int]:
    """Which sentences of the printed question a denial names; empty for a plain "Nein"."""
    return {index for index, part in enumerate(_SAFETY_PARTS) if part.search(text or "")}


def safety_item_status(text: str) -> str:
    """
    Classify a reply to a safety-relevant item without a model.

    "denied"  – every sentence is a recognisable denial; the interview may go on.
    "concern" – the reply affirms, qualifies or describes the topic; pause.
    "partial" – only one part is denied ("Keine Suizidgedanken."); the rest of the
                printed question is asked once more.
    "open"    – neither (question back, refusal, other topic, free wording);
                the caller decides, and an answer that stays undecided pauses.
    """
    sentences = [" ".join(part.split()).strip(" ,")
                 for part in re.split(r"[.!;\n]+", text or "") if part.strip(" ,")]
    if sentences and "?" not in text and all(_DENIAL.fullmatch(sentence) for sentence in sentences):
        # A denial that names only one topic says nothing about the others.
        named = denied_safety_parts(text)
        return "partial" if named and len(named) < len(_SAFETY_PARTS) else "denied"
    return "concern" if _CONCERN.search(text or "") else "open"
