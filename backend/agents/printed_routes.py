"""Conservative episode routing and explicit clinician adjudication for printed rows."""
from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path
import re


_MONTHS = ("januar", "februar", "märz", "april", "mai", "juni", "juli", "august", "september", "oktober", "november", "dezember")
_SEASONS = {"frühjahr": (3, 4, 5), "frühling": (3, 4, 5), "sommer": (6, 7, 8), "herbst": (9, 10, 11), "winter": (12, 1, 2)}
# Only words that name the present. "auch" and "wieder" alone say nothing about time ("danach konnte ich wieder arbeiten").
_STILL_GOING = re.compile(
    r"\b(?:seit(?!dem nicht)|immer noch|noch immer|noch (?:an|heute|jetzt|nicht vorbei)|heute|gestern|jetzt|aktuell|gerade|derzeit|momentan|"
    r"weiterhin|dauert|hält|anhält|"
    r"(?:letzten?|diesen?|diesem) monats?|letzte[rmn]? wochen?|vor (?:\w+ )?tag\w*|vor (?:einer|zwei|drei|vier|[1-4]|ein paar|wenigen|einigen) wochen?)\b")


_END_STATED = re.compile(
    rf"(?:\bbis|[-–])\s*(?:[a-zäöüß]+\.?\s+){{0,3}}?(?:\d{{1,2}}\. ?)?(?:{'|'.join(_MONTHS)})\b(?: \d{{4}})?|"
    rf"\b(?:endete|geendet|aufgehört|hörte)\b[^,;!?]{{0,25}}\b(?:{'|'.join(_MONTHS)})\b(?: \d{{4}})?")
# "jetzt geht es mir wieder gut", "im Dezember ging es mir wieder gut", "seit Mai bin ich gesund"
_RECOVERY = re.compile(
    r"(?<!bis )(?<!bis zum )\b(?:"
    r"(?:(?:im|am|ab|anfang|mitte|ende|\d{1,2}\.) )+(?:" + "|".join(_MONTHS) + r")(?: \d{4})? |"
    r"seit(?: [\w.]+){1,4}? |"
    r"(?:jetzt|nun|heute|mittlerweile|inzwischen|aktuell|gerade|zurzeit|momentan|seitdem|seither|danach) )?"
    r"(?:geht|ging|gehts|gings|geht['’`]s|ging['’`]s|ist|bin|fühle|war|wurde)"
    r"(?: (?!(?:nicht|nie|kein\w*|kaum|weniger|so)\b)\w+){0,4}? "
    r"(?:gut|besser|gesund|normal|stabil|fit|okay|ok|vorbei|weg|in ordnung|beim alten)\b")
# "vom 1. November bis", "begann Anfang November und endete": for the period only the end matters.
_START_OF_RANGE = re.compile(
    r"\b(?:vom?|von|ab)\b[^,;!?]{0,40}?(?=\bbis\b)|"
    r"\b(?:begann|begonnen|angefangen|fing|anfing|start\w+)\b[^;!?]{0,45}?(?=\b(?:endete|geendet|aufgehört|hörte|bis)\b)")
_YEAR = r"((?:19|20)\d\d|\d\d)"
_AMOUNT = r"(?!\d|[.,/]\d|\s*(?:stunden?|tage?n?|wochen?|monate?n?|jahre?n?|kilo\w*|kg|prozent|uhr|mal)\b)"


_SHORT_MONTHS = {"jan": 1, "feb": 2, "febr": 2, "mär": 3, "mrz": 3, "apr": 4, "jun": 6, "jul": 7, "aug": 8, "sep": 9, "sept": 9, "okt": 10, "nov": 11, "dez": 12}
_ORDINALS = ("ersten", "zweiten", "dritten", "vierten", "fünften", "sechsten", "siebten", "achten", "neunten", "zehnten", "elften", "zwölften",
             "dreizehnten", "vierzehnten", "fünfzehnten", "sechzehnten", "siebzehnten", "achtzehnten", "neunzehnten", "zwanzigsten",
             *(f"{one}undzwanzigsten" for one in ("ein", "zwei", "drei", "vier", "fünf", "sechs", "sieben", "acht", "neun")),
             "dreißigsten", "einunddreißigsten")


def _written_dates(words: str) -> str:
    """"1.4.", "01.04", "01/04/2026", "2026-04-01" and "04/2026" become "1. april 2026"."""
    def written(day, month, year):
        year = "" if not year else year if len(year) == 4 else "20" + year
        return f"{day + '. ' if day else ''}{_MONTHS[int(month) - 1]} {year} "
    # "20 november", "20ten nov", "zwanzigsten November"
    names = "|".join(_MONTHS)
    words = re.sub(rf"\b({'|'.join(sorted(_ORDINALS, key=len, reverse=True))})(?= (?:{names}|{'|'.join(_SHORT_MONTHS)})\b)",
                   lambda m: f"{_ORDINALS.index(m[1]) + 1}.", words)
    words = re.sub(rf"\b(\d{{1,2}})(?:\.|ten|sten|te)? ?({'|'.join(sorted(_SHORT_MONTHS, key=len, reverse=True))})\b\.?",
                   lambda m: f"{m[1]}. {_MONTHS[_SHORT_MONTHS[m[2]] - 1]}", words)
    words = re.sub(rf"\b(\d{{1,2}})(?:\.|ten|sten|te)? ?({names})\b", r"\1. \2", words)
    month = r"(0?[1-9]|1[0-2])"
    words = re.sub(rf"\b((?:19|20)\d\d)-{month}-(\d{{1,2}})\b", lambda m: written(m[3], m[2], m[1]), words)
    words = re.sub(rf"\b(\d{{1,2}})[./] ?{month}[./] ?{_YEAR}\b", lambda m: written(m[1], m[2], m[3]), words)
    words = re.sub(rf"(?<![\d./]){month}[./]((?:19|20)\d\d)\b", lambda m: written("", m[1], m[2]), words)
    return re.sub(rf"(?<![\d./,])(\d{{1,2}})[./] ?{month}\b{_AMOUNT}[./]?", lambda m: written(m[1], m[2], ""), words)


def earlier_time_only(text: str, today: date | None = None) -> bool:
    """
    "Ja, im Frühjahr" to a question about the last month: every time named lies before it.

    True only if a calendar time is named, none of them reaches into the last month and nothing
    says that it goes on. The caller then asks once more; the answer is never turned into a no.
    """
    today = today or date.today()
    words = _written_dates(text.casefold())
    # "Dezember letzten Jahres" is a year, not a recent December.
    for name, back in ((r"vorletzte[nsm]?", 2), (r"(?:letzte|vorige|vergangene)[nsm]?", 1)):
        words = re.sub(rf"\b(?:im |des )?{name} jahr(?:es|s)?\b", f" {today.year - back} ", words)
    # "jetzt geht es mir wieder gut", "im Dezember ging es mir wieder gut": the recovery with its date, not the phase.
    words = " ".join(words.split())
    words = _RECOVERY.sub(" ", words)
    # "jetzt nicht mehr" says that it is over, not when: "Ja, aber jetzt nicht mehr" can mean yesterday.
    words = re.sub(r"\b(?:seitdem|seither|jetzt|heute|aktuell|gerade|derzeit|momentan|danach)(?: \w+)? nicht(?: mehr)?\b", " ", words)
    # "seit April nicht mehr" is over since April; "seit gestern nicht mehr" reaches into the last month.
    words = re.sub(r"\bseit ((?:\w+ ){1,3})nicht mehr\b", r"vor \1", words)
    words, last = re.subn(r"\b(?:letzte[nrs]?|vorige[nrs]?|vergangene[nrs]?) (?:frühjahr|frühling|sommer|herbst|winter)\b", " ", words)
    words = _START_OF_RANGE.sub(" ", words)
    words = re.sub(rf"\b(anfang|mitte) (?={'|'.join(_MONTHS)})", lambda m: "10. " if m[1] == "anfang" else "20. ", words)
    # A stated end settles it. What is said about the time since then is never interpreted, because
    # "seit Dezember geht's wieder" is a recovery: the period is asked again, also after a relapse.
    if _END_STATED.search(words):
        words = " ".join(end[0] for end in _END_STATED.finditer(words))
    if not _END_STATED.search(words) and _STILL_GOING.search(words) or re.match(r"\W*nein\b", words):
        return False
    if re.search(r"\b(?:begann\w*|begonnen|angefangen|fing\w*|anfing\w*|start\w+)\b", words) and not re.search(
            r"\b(?:ende\w*|geendet|bis|vorbei|dauerte|gedauert|aufgehört|hörte)\b", words):
        return False  # onset alone gives no evidence that it ended
    start = today - timedelta(days=31)
    recent = {start.month, today.month}
    named = [True] * last
    for number, name in enumerate(_MONTHS, 1):
        # Every mention counts: "vom 10. November bis zum 29. November" reaches into the last month.
        for found in re.finditer(rf"\b(?:(\d{{1,2}})\. ?)?{name}\b", words):
            # "am 3. November" on 25 December: the month before, but longer ago than the last month.
            early_day = found[1] and number == start.month != today.month and int(found[1]) < start.day
            named.append(number not in recent or bool(early_day))
    # "letzten Winter", "Frühsommer", "Spätherbst"
    named += [recent.isdisjoint(months) for name, months in _SEASONS.items() if re.search(rf"\b(?:früh|spät|hoch)?{name}s?\b", words)]
    years = [int(year) for year in re.findall(r"\b(?:19|20)\d\d\b", words)]
    if re.search(r"\bvor (?:etwa |ungefähr |rund )?(?:fünf|sechs|sieben|acht|neun|zehn|zwölf|[5-9]|[1-9]\d) wochen\b", words):
        named.append(True)
    if years and max(years) < start.year:
        named = [True]
    elif years and not named:
        named = [False]
    if "und" not in words.split() and re.search(r"\bvor (?:\w+ )?(?:einem jahr|jahren)\b", words):
        named = [True]  # "im Dezember vor zwei Jahren"
    if re.search(r"\bvor (?:\w+ ){0,2}(?:monaten|jahren)\b|\bvor (?:\w+ )?einem (?:halben|dreiviertel) jahr\b|\bvor (?:über |mehr als )?einem jahr\b|\b(?:in meiner|in der) (?:jugend|kindheit)\b"
                 r"|\bvor (?:sehr )?(?:langem|längerem|ewigkeiten)\b", words):
        named.append(True)
    return bool(named) and all(named)


def previous_period_only(text):
    words = text.casefold()
    if earlier_time_only(text):
        return True
    # Onset alone gives no evidence that the episode ended before this month.
    old = r"vor (?:(?:etwa|ungefähr) )?(?:[2-9]\d*|[1-9]\d+|zwei|drei|vier|fünf|sechs|sieben|acht|neun|zehn) (?:monaten|jahren)"
    ended = re.search(rf"(?:endete|vorbei seit|endete etwa|endete ungefähr) {old}\b", words)
    short_episode = re.search(rf"{old}\b.*?\b(?:[1-7]|ein|zwei|drei|vier|fünf|sechs|sieben) tage? gedauert", words)
    occurred = re.search(rf"(?:das|es|die phase) war {old}\b", words)
    return bool(ended or short_episode or occurred) and not re.search(
        r"\b(?:gestern|vorgestern|heute|bis jetzt|dauert|hält|noch an|auch jetzt|seit \w+tag|noch immer|immer noch|bis heute|seitdem|wieder|weiterhin|diesem monat|letzte[rmn]? woche|vor (?:wenigen|[1-7]|ein paar|zwei|drei|vier|fünf|sechs|sieben) tagen)\b", words
    )


_MANIC_SYMPTOMS = ("GRANDIOSITY", "SLEEP", "TALK", "THOUGHTS", "DISTRACTION", "MOTOR", "RISK")
_DEPRESSIVE_SYMPTOMS = ("APPETITE", "SLEEP", "MOTOR", "ENERGY", "GUILT", "FOCUS", "SUICIDALITY")


def _reading(record):
    """Yes/no reading of one closed record. Skipped, open and unclear answers stay None."""
    if not record or record.get("status") != "answered":
        return None
    answer = record.get("item_answer") or record.get("screen_answer")
    if answer in ("ja", "nein"):
        return answer
    turns = record.get("turns") or []
    if len(turns) == 1 and turns[0]["answer"].strip().casefold().rstrip(".!") == "nein":
        return "nein"
    return None


def _answers_decision(prefix, scope, symptom, records):
    """
    Decide a printed row from clear participant answers, or return None.

    Only outcomes that no further answer could change are decided here. The
    result shortens the interview; the clinical assessment stays with a person.
    """
    latest = {record["item_id"]: record for record in records}

    def read(field):
        return _reading(latest.get(f"{prefix}_{scope}_{field}"))

    def screen(name):
        key = f"{prefix}_{name}" + ("_CURRENT" if scope == "RECENT" else "")
        record = latest.get(key) or {}
        derived = record.get("screen_answer") if record.get("screen_answer_from") else None
        return derived or _reading(record)

    def result(outcome, *fields):
        return outcome, sorted(f"{prefix}_{scope}_{field}" for field in fields)

    if prefix == "M":
        impact = ("FUNCTION", "HOSPITAL", "BELIEFS", "VOICES")
        if symptom == "VOICES" and all(read(field) == "nein" for field in impact):
            return result("nein", *impact)
        if symptom == "WEEK":
            if read("WEEK") == "ja":
                return result("ja", "WEEK")
            hospital = (latest.get(f"M_{scope}_HOSPITAL") or {}).get("item_details") or {}
            if read("HOSPITAL") == "ja" and hospital.get("harm_prevention") == "ja":
                # Printed page 38: a necessary hospital stay replaces the week.
                return result("ja", "HOSPITAL")
            if read("WEEK") == "nein" and read("HOSPITAL") == "nein":
                return result("nein", "WEEK", "HOSPITAL")
        if symptom == "FOUR_DAYS" and read("FOUR_DAYS") == "nein" and read("HOSPITAL") == "nein":
            return result("nein", "FOUR_DAYS", "HOSPITAL")
        if symptom == "RISK":
            denied = [field for field in _MANIC_SYMPTOMS if read(field) == "nein"]
            only_irritable = screen("ELEVATED") == "nein" and screen("EXPANSIVE") == "nein"
            if len(_MANIC_SYMPTOMS) - len(denied) < (4 if only_irritable else 3):
                return result("nein", *denied)
        if symptom == "OBSERVED":
            denied = [field for field in ("CHANGE", "OBSERVED") if read(field) == "nein"]
            if denied:
                return result("nein", *denied)
    elif symptom == "SYMPTOMS_CURRENT":
        denied = []
        for field in _DEPRESSIVE_SYMPTOMS:
            details = (latest.get(f"D_{scope}_{field}") or {}).get("item_details") or {}
            # Weight change counts without a daily appetite change, so APPETITE needs a full "nein".
            incomplete = field != "APPETITE" and "nein" in (details.get("daily"), details.get("observable"))
            if read(field) == "nein" or incomplete:
                denied.append(field)
        core = [name for name in ("LOW_MOOD", "LOSS_INTEREST") if screen(name) == "nein"]
        # Nine printed symptoms, five needed: from five denials on it cannot be met.
        if len(denied) + len(core) >= 5:
            return result("nein", *denied)
    elif symptom == "FUNCTION" and read("FUNCTION") == "nein":
        distress = latest.get(f"D_{scope}_DISTRESS") or {}
        turns = distress.get("turns") or []
        if distress.get("status") == "answered" and len(turns) == 1 and re.fullmatch(
            r"\s*(?:nein|gar nicht|überhaupt nicht|nein, (?:gar|überhaupt) nicht)[.!]?\s*", turns[0]["answer"], re.IGNORECASE
        ):
            return result("nein", "DISTRESS", "FUNCTION")
    return None


def episode_status(prefix, records, screens, outcomes=None):
    """
    Is there a possible current and a possible past episode (printed pages 48, 52, 56)?

    "nein" needs a denied screen, a failed printed row or the clinician's "nein".
    Anything undecided stays None, so the severity block is not opened by a guess.
    """
    status = {}
    for scope, screen, core in (
        ("RECENT", f"{prefix}_CURRENT", "M_RECENT_CORE" if prefix == "M" else "D_RECENT_TWO_WEEKS"),
        ("PREVIOUS", f"{prefix}_PAST", "M_PREVIOUS_CORE" if prefix == "M" else "D_PREVIOUS_TWO_WEEKS"),
    ):
        boxes = list(((outcomes or {}).get(scope) or {}).values())
        failed = any(
            record["item_id"].startswith(f"{prefix}_{scope}_")
            and (decision := record.get("printed_decision"))
            and _ends_episode(prefix, decision)
            for record in records
        )
        if "ja" in boxes:
            value = "ja"
        elif not failed and any(box == "pending_clinical_review" for box in boxes):
            value = None
        elif failed or (boxes and all(box == "nein" for box in boxes)):
            value = "nein"
        elif screens.get(screen) == "nein" or screens.get(core) == "nein":
            value = "nein"
        elif screens.get(screen) == "ja" and (prefix == "M" or screens.get(core) == "ja"):
            value = "ja"
        else:
            value = None
        status[f"{prefix}_{scope}_EPISODE"] = value
    return status


def mania_only_earlier(records, status, outcomes=None):
    """
    A possible earlier manic episode, while the current one is not manic (printed page 48).

    Page 48 asks about the last month when the manic episode is in the past. A current
    hypomanic episode does not replace it. Unclear cases return False and stay with status.
    """
    if status.get("M_PREVIOUS_EPISODE") != "ja":
        return False
    manic = {}
    for scope in ("RECENT", "PREVIOUS"):
        box = ((outcomes or {}).get(scope) or {}).get("7")
        ruled_out = any(
            record["item_id"].startswith(f"M_{scope}_")
            and 7 in ((record.get("printed_decision") or {}).get("negative_outcome_rows") or [])
            for record in records
        )
        manic[scope] = box if box in ("ja", "nein") else "nein" if ruled_out else None
    if outcomes and manic["PREVIOUS"] != "ja":
        return False
    return manic["RECENT"] == "nein" and manic["PREVIOUS"] != "nein"


def bipolar_ii_severity_due(records):
    """
    Printed page 52: severity of an earlier hypomanic episode without a current one.

    Only needed when the block of page 48 was not asked, for example because a
    current manic episode was recorded and Bipolar I was then excluded.
    """
    latest = {record["item_id"]: record for record in records}
    if (latest.get("BIPOLAR_II_REVIEW") or {}).get("module_outcome") != "ja":
        return False
    if (latest.get("M_LAST_MONTH_DISTRESS") or {}).get("status") in ("answered", "skipped"):
        return False
    outcomes = (latest.get("M_EPISODE_REVIEW") or {}).get("episode_outcomes") or {}
    return ((outcomes.get("PREVIOUS") or {}).get("8") == "ja"
            and (outcomes.get("RECENT") or {}).get("8") in ("nein", "excluded"))


def _ends_episode(prefix, decision):
    """Printed rows whose outcome rules out every episode type of this block."""
    ending = {("M", 1, "nein"), ("M", 4, "nein"), ("M", 5, "nein"),
              ("D", 1, "nein"), ("D", 2, "nein"), ("D", 3, "nein"), ("D", 4, "ja")}
    return (prefix, decision.get("row"), decision.get("outcome")) in ending


def printed_successor(item, records, default, reviewer=None):
    """Use only the current episode's records. An unknown criterion stays unassessed."""
    prefix, _, field = item["id"].partition("_")
    scope, _, symptom = field.partition("_")
    if scope not in {"RECENT", "PREVIOUS"}:
        return default, None
    episode = f"{prefix}_{scope}_"
    end = prefix + ("_PAST" if scope == "RECENT" else "_LAST_MONTH_GATE")
    count = "D_EPISODE_COUNT" if scope == "RECENT" else "D_PREVIOUS_EPISODE_COUNT"
    # The operator reads the printed row and its instructions in the cited edition.
    # A decision controls only this episode. Marks refer to the numbered outcome boxes.
    rules = {
        ("M", "ACTIVITY"): (36, 1, episode + "FUNCTION", end, {"nein": [7, 8]}),
        ("M", "VOICES"): (37, 2, episode + "WEEK", episode + "FOUR_DAYS", {"nein": [7]}),
        ("M", "WEEK"): (38, 3, episode + "GRANDIOSITY", episode + "FOUR_DAYS", {"nein": [7]}),
        ("M", "FOUR_DAYS"): (38, 4, episode + "GRANDIOSITY", end, {"nein": [8]}),
        ("M", "RISK"): (39, 5, default, end, {"nein": [8]}),
        ("M", "OBSERVED"): (39, 5, episode + "CAUSES", end, {"nein": [8]}),
        ("M", "CAUSES"): (39, 6, default, default, {}),
        ("D", "TWO_WEEKS"): (45, 1, count, end, {"nein": [5]}),
        ("D", "SYMPTOMS_CURRENT"): (46, 2, episode + "DISTRESS", end, {"nein": [5]}),
        ("D", "FUNCTION"): (47, 3, episode + "CAUSES", end, {"nein": [5]}),
        ("D", "CAUSES"): (47, 4, default, default, {"ja": [5]}),
    }
    rule = rules.get((prefix, symptom))
    if not rule:
        return default, None
    page, row, yes, no, negative_marks = rule
    condition = f"{episode} · Gedrucktes Item {row} einschließlich der zugehörigen Hinweise bewerten."
    if not reviewer and (decided := _answers_decision(prefix, scope, symptom, records)):
        outcome, evidence_items = decided
        return {"ja": yes, "nein": no}[outcome], dict(
            page=page, row=row, outcome=outcome, negative_outcome_rows=negative_marks.get(outcome, []),
            evidence_items=evidence_items, basis="participant_answers", requires_clinical_confirmation=True,
        )
    if symptom == "RISK":
        # The hint on page 38 stands before row 5: go on only with enough symptoms.
        if not reviewer:
            return default, None
        condition = (f"{episode} · Hinweis auf Druckseite 38: Sind mindestens 3 Begleitsymptome erfüllt "
                     "(4, wenn die Stimmung nur reizbar ist)?")
        page, row = 38, 0
    relevant = [record for record in records if record["item_id"].startswith(episode)
                or ("_RECENT_" not in record["item_id"] and "_PREVIOUS_" not in record["item_id"])]
    outcome = reviewer(page, row, condition, relevant) if reviewer else None
    if symptom == "RISK":
        row = 5
    audit = dict(page=page, row=row, outcome=outcome or "pending_clinical_review",
                 negative_outcome_rows=negative_marks.get(outcome, []))
    if symptom == "CAUSES" and outcome == "ja":
        audit["requires_external_module"] = True
    return {"ja": yes, "nein": no}.get(outcome, default), audit


def _episode_boxes(records, review_id, rows):
    """Clinician's episode boxes, or None if this review has not been recorded."""
    outcomes = next((r["episode_outcomes"] for r in records
                     if r["item_id"] == review_id and r.get("episode_outcomes")), None)
    if outcomes is None:
        return None
    screens = {r["item_id"]: r.get("screen_answer") for r in records}
    prefix = review_id[0]
    found = []
    for scope, boxes in outcomes.items():
        denied = "nein" in (screens.get(f"{prefix}_LIFETIME"),
                            screens.get(f"{prefix}_{'CURRENT' if scope == 'RECENT' else 'PAST'}"))
        for row in rows:
            if row in boxes:
                # Not assessed is missing information unless the participant denied the phase.
                value = boxes[row]
                found.append(("nein" if denied else None) if value == "unassessed" else value)
    return found


def _required_by_episodes(item_id, row, records):
    """
    Answer that the recorded episode boxes allow for a module row that refers to them.

    Returns (applies, answer): answer is "ja" or "nein" when the boxes settle the
    row, and None while an episode is still open.
    """
    sources = {
        ("BIPOLAR_I_REVIEW", 1): ("M_EPISODE_REVIEW", ("7",)),
        ("BIPOLAR_II_REVIEW", 1): ("M_EPISODE_REVIEW", ("8",)),
        ("BIPOLAR_II_REVIEW", 2): ("D_EPISODE_REVIEW", ("5",)),
        ("MAJOR_DEPRESSION_REVIEW", 1): ("D_EPISODE_REVIEW", ("5",)),
        ("MAJOR_DEPRESSION_REVIEW", 3): ("M_EPISODE_REVIEW", ("7", "8")),
    }
    if (item_id, row) not in sources:
        return False, None
    boxes = _episode_boxes(records, *sources[item_id, row])
    if boxes is None:
        return False, None
    if "ja" in boxes:
        return True, "ja"
    if any(box in (None, "pending_clinical_review") for box in boxes):
        return True, None
    return True, "nein"


def clinician_review(item_id, records, reviewer):
    """Record the clinician's episode boxes and disorder-module dispositions."""
    if item_id in {"M_EPISODE_REVIEW", "D_EPISODE_REVIEW"}:
        manic = item_id.startswith("M")
        page, rows = (39, (7, 8)) if manic else (47, (5,))
        results = {}
        for scope in ("RECENT", "PREVIOUS"):
            episode = item_id[0] + "_" + scope + "_"
            evidence = [r for r in records if r["item_id"].startswith(episode)]
            negative = {row for r in evidence for row in r.get("printed_decision", {}).get("negative_outcome_rows", [])}
            if not evidence or not any(r.get("turns") for r in evidence):
                results[scope] = {str(row): "unassessed" for row in rows}
                continue
            boxes = {}
            for row in rows:
                if row in negative:
                    value = "nein"
                elif row == 8 and boxes.get("7") != "nein":
                    value = "excluded" if boxes.get("7") == "ja" else "pending_clinical_review"
                else:
                    value = reviewer(page, row, episode + " · Gedrucktes Ergebnis bewerten.", evidence) if reviewer else None
                boxes[str(row)] = value or "pending_clinical_review"
            results[scope] = boxes
        return {"episode_outcomes": results}

    pages = {"BIPOLAR_I_REVIEW": (48, ["nein", "ja"]),
             "BIPOLAR_II_REVIEW": (52, ["nein", "nein"]),
             "MAJOR_DEPRESSION_REVIEW": (56, ["nein", "ja", "ja"])}
    if item_id not in pages:
        return {}
    prior = {r["item_id"]: r.get("module_outcome") for r in records}
    required = {"BIPOLAR_I_REVIEW": [], "BIPOLAR_II_REVIEW": ["BIPOLAR_I_REVIEW"],
                "MAJOR_DEPRESSION_REVIEW": ["BIPOLAR_I_REVIEW", "BIPOLAR_II_REVIEW"]}[item_id]
    if any(prior.get(key) == "ja" for key in required):
        return {"module_outcome": "excluded"}
    if not reviewer or any(prior.get(key) != "nein" for key in required):
        return {"module_outcome": "pending_clinical_review"}
    page, exclusions = pages[item_id]
    boxes = {}
    final = len(exclusions) + 1
    for row, exclusion in enumerate(exclusions, 1):
        settled, expected = _required_by_episodes(item_id, row, records)
        # Footnote 10 only concerns a manic episode, so a hypomanic one always excludes.
        manic_exception = (
            item_id == "MAJOR_DEPRESSION_REVIEW" and row == 3 and expected == "ja"
            and "ja" not in (_episode_boxes(records, "M_EPISODE_REVIEW", ("8",)) or [])
        )
        if settled and not manic_exception:
            # This row only repeats the episode result, so it cannot contradict it.
            value = expected
        else:
            condition = "Gedrucktes Item mit seinen Hinweisen und Fußnoten bewerten."
            if item_id == "MAJOR_DEPRESSION_REVIEW" and row == 3:
                condition += (" Fußnote 10: Eine eindeutig substanz- oder medikamenteninduzierte manische "
                              "Episode schließt Major Depression nicht aus.")
            value = reviewer(page, row, condition, records)
        boxes[str(row)] = value or "pending_clinical_review"
        if value is None:
            return {"module_outcome": "pending_clinical_review", "clinical_rows": boxes}
        if value == exclusion:
            boxes[str(final)] = "nein"
            return {"module_outcome": "nein", "clinical_rows": boxes}
    outcome = reviewer(page, final, "Gedrucktes Gesamtergebnis bewerten.", records)
    boxes[str(final)] = outcome or "pending_clinical_review"
    return {"module_outcome": boxes[str(final)], "clinical_rows": boxes}


def console_reviewer(page, row, condition, records):
    print(f"Fachliche Prüfung · Druckseite {page}, Item {row}\n{condition}")
    if row:
        register = Path(__file__).resolve().parents[2] / "study_content" / "diamond_source_register.json"
        cells = json.loads(register.read_text(encoding="utf-8"))["printed_tables"][f"{page}.{row}"]
        for column in zip(*cells):
            print(" ".join(fragment for fragment in column if fragment))
    for record in records:
        if record.get("turns"):
            for turn in record["turns"]:
                print(record["item_id"], turn["prompt"], turn["answer"])
        for key in ("printed_decision", "episode_outcomes", "module_outcome"):
            if key in record:
                print(record["item_id"], key, record[key])
    while True:
        try:
            answer = input("Fachliche Bewertung [ja/nein/offen]: ").strip().lower()
        except EOFError:
            return None
        if answer in {"ja", "nein", "offen"}:
            return answer if answer != "offen" else None
