"""Export, withdraw or delete research data (MAGI-37). Stop the chatbot first.

  python -m scripts.research_data export --out exports/2027-01-20
  python -m scripts.research_data withdraw --pseudonym P-1234ABCD
  python -m scripts.research_data delete --pseudonym P-1234ABCD            (preview only)
  python -m scripts.research_data delete --pseudonym P-1234ABCD --confirm  (cannot be undone)

Without --pseudonym the participant code is asked for, so it never appears in the shell history.
"""
import argparse
import getpass
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

NOT_REACHED = ("Not removed from here: earlier exports, database backups, files copied to other "
               "computers, Drive or e-mail. Please remove those by hand.")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--records-dir", type=Path, default=ROOT / "session_records")
    parser.add_argument("--audit-file", type=Path, default=ROOT / "logs" / "data_requests.jsonl")
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export")
    export.add_argument("--out", type=Path, required=True, help="new folder; an existing one is refused")
    export.add_argument("--pseudonym")
    commands.add_parser("withdraw").add_argument("--pseudonym")
    delete = commands.add_parser("delete")
    delete.add_argument("--pseudonym")
    delete.add_argument("--confirm", action="store_true")
    args = parser.parse_args(argv)

    from backend.database import research_data

    try:
        if args.command == "export":
            result = research_data.write_export(args.out, args.records_dir, args.pseudonym)
            print(json.dumps({"counts": result["counts"], "content_sha256": result["content_sha256"]}, indent=2))
            return 0
        who = {"pseudonym": args.pseudonym} if args.pseudonym is not None else {
            "participant_code": getpass.getpass("Participant code: ")}
        if args.command == "withdraw":
            print(json.dumps(research_data.withdraw_consent(args.audit_file, **who), indent=2))
        elif not args.confirm:
            print(json.dumps(research_data.preview(args.records_dir, **who), indent=2))
            print("Preview only. Add --confirm to delete this for good.")
        else:
            print(json.dumps(research_data.delete_participant(args.records_dir, args.audit_file, **who), indent=2))
            print(NOT_REACHED)
    except (LookupError, ValueError, RuntimeError, FileExistsError) as exc:
        print(f"Nothing was changed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
