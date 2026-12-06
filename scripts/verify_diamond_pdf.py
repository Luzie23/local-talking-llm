"""Verify every registered German clinical string on its assigned printed page."""
import argparse
import hashlib
import json
import re
from pathlib import Path

import pdfplumber


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    pdf = parser.parse_args().pdf
    root = Path(__file__).resolve().parents[1]
    reference = json.loads((root / "study_content/diamond_source_register.json").read_text())
    if hashlib.sha256(pdf.read_bytes()).hexdigest() != reference["pdf_sha256"]:
        raise SystemExit("PDF fingerprint differs from the audited edition.")
    failures = []
    pages = {}
    checked = 0
    with pdfplumber.open(pdf) as document:
        for item, row in reference["items"].items():
            number = row["page"]
            if number not in pages:
                page = document.pages[number]
                mid = page.width / 2
                regions = [page, page.crop((0, 0, mid, page.height)),
                           page.crop((mid, 0, page.width, page.height))]
                if number == 38:
                    regions.extend(page.crop((left, 456, right, 633))
                                   for left, right in ((36, 251), (253, 594)))
                pages[number] = [" ".join((r.extract_text() or "").split()) for r in regions]
            for value in filter(None, [row["question"], row["intro"], *row["probes"]]):
                checked += 1
                if not any(value in segment for segment in pages[number]):
                    failures.append(f"{item} (printed page {number}): {value}")
        tables = {}
        for page_number in sorted({int(key.split(".")[0]) for key in reference["printed_tables"]}):
            for table in document.pages[page_number].find_tables():
                cells = table.extract()
                numbered = re.match(r"^(\d+)\. ", cells[0][0] or "")
                if numbered:
                    key = f"{page_number}.{numbered[1]}"
                    tables[key] = [[" ".join(cell.split()) if cell else "" for cell in row] for row in cells]
        if tables != reference["printed_tables"] or len(tables) != 23:
            failures.append("The printed clinician decision tables differ from the reference.")
    if failures:
        raise SystemExit("\n".join(failures))
    print(f"{checked} registered text occurrences verified across {len(reference['items'])} clinical items. All 23 printed decision tables verified.")


if __name__ == "__main__":
    main()
