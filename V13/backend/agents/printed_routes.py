"""Conservative episode routing and explicit clinician adjudication for printed rows."""
from __future__ import annotations

import json
from pathlib import Path
import re


def previous_period_only(text):
    words = text.casefold()
    # Onset alone gives no evidence that the episode ended before this month.
    old = r"vor (?:(?:etwa|ungefähr) )?(?:[2-9]\d*|[1-9]\d+|zwei|drei|vier|fünf|sechs|sieben|acht|neun|zehn) (?:monaten|jahren)"
    ended = re.search(rf"(?:endete|vorbei seit|endete etwa|endete ungefähr) {old}\b", words)
    short_episode = re.search(rf"{old}\b.*?\b(?:[1-7]|ein|zwei|drei|vier|fünf|sechs|sieben) tage? gedauert", words)
    occurred = re.search(rf"(?:das|es|die phase) war {old}\b", words)
    return bool(ended or short_episode or occurred) and not re.search(
        r"\b(?:noch immer|immer noch|bis heute|seitdem|wieder|weiterhin|diesem monat|letzte[rmn]? woche|vor (?:wenigen|[1-7]|ein paar|zwei|drei|vier|fünf|sechs|sieben) tagen)\b", words
    )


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
    if prefix == "D" and symptom == "SYMPTOMS_CURRENT":
        # Even with both core symptoms present, five clear additional negatives
        # leave at most four possible symptoms in this episode.
        groups = {"APPETITE", "SLEEP", "MOTOR", "ENERGY", "GUILT", "FOCUS", "SUICIDALITY"}
        denied = {r["item_id"] for r in records if r["item_id"].startswith(episode)
                  and r["item_id"][len(episode):] in groups and r["status"] == "answered"
                  and len(r["turns"]) == 1 and r["turns"][0]["answer"].strip().casefold().rstrip(".!") == "nein"}
        if len(denied) >= 5 and not reviewer:
            return no, dict(page=page, row=row, outcome="nein", negative_outcome_rows=[5],
                            evidence_items=sorted(denied))
    relevant = [record for record in records if record["item_id"].startswith(episode)
                or ("_RECENT_" not in record["item_id"] and "_PREVIOUS_" not in record["item_id"])]
    outcome = reviewer(page, row, condition, relevant) if reviewer else None
    audit = dict(page=page, row=row, outcome=outcome or "pending_clinical_review",
                 negative_outcome_rows=negative_marks.get(outcome, []))
    if symptom == "CAUSES" and outcome == "ja":
        audit["requires_external_module"] = True
    return {"ja": yes, "nein": no}.get(outcome, default), audit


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
        value = reviewer(page, row, "Gedrucktes Item mit seinen Hinweisen und Fußnoten bewerten.", records)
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
