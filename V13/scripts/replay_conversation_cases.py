"""Replay synthetic German replies through /api/chat using the active guide and local Ollama."""
import argparse
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "backend")]

CASES = {
    "rephrase": ("D_RECENT_TWO_WEEKS", ["Was bedeutet fast jeden Tag?"] * 5),
    "intensity": ("D_RECENT_DISTRESS", ["Das belastet mich sehr."]),
    "lifetime": ("M_ELEVATED", ["Ich glaube, schon. Es war vor ungefähr acht Monaten."]),
    "explicit_distress": ("M_ELEVATED", [
        "Ja, damals war meine Stimmung tagelang viel zu gut und ich bekam Probleme. Das belastet mich sehr."
    ]),
    "loss": ("M_ELEVATED", ["Mein Vater ist gestorben und er fehlt mir jeden Tag.",
                            "Die Beerdigung war gestern und ich bin immer noch traurig."]),
    "uncertainty": ("M_ELEVATED", ["Ich weiß nicht mehr, ob das vier Tage waren. Es ist mir peinlich, dass ich das vergessen habe."]),
    "clarification": ("M_ELEVATED", ["Was meinen Sie mit im siebten Himmel?"]),
    "refusal": ("M_ELEVATED", ["überspringen"]),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    os.environ["DATABASE_URL"] = "sqlite://"
    from tests.test_diamond_mood import TestDiamondMood, app
    from llm_provider import create_llm
    model = create_llm("ollama", "gemma3:4b", temperature=0.7)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as file:
        for repeat in range(1, args.runs + 1):
            for name, (target, answers) in CASES.items():
                case = TestDiamondMood()
                case.guide_filename = "diamond_mood_de.yaml"
                try:
                    case.setUp()
                    case.start()
                    case.guide._move_to(target)
                    with patch.object(app, "llm", model):
                        for answer in answers:
                            item = case.current()
                            result = case.answer(answer)
                            row = dict(repeat=repeat, scene=name, item=item, patient=answer, **result)
                            file.write(json.dumps(row, ensure_ascii=False) + "\n")
                            file.flush()
                            if case.guide.is_finished() or case.guide.paused or case.current() != target:
                                break
                finally:
                    case.doCleanups()


if __name__ == "__main__":
    main()
