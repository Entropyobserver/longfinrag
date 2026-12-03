"""Create the manual currency/unit audit template."""

from __future__ import annotations

import csv
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[4]
INVENTORY = PROJECT_ROOT / "results" / "01_data_preparation" / "00_pdf_extraction" / "01_audit" / "pdf_inventory.csv"
OUT = PROJECT_ROOT.parents[1] / "data" / "01_data_preparation" / "00_pdf_extraction" / "01_audit" / "currency_unit_audit.csv"


def main() -> None:
    if not INVENTORY.exists():
        raise FileNotFoundError(f"Run 01_build_pdf_inventory.py first: {INVENTORY}")

    with INVENTORY.open("r", newline="", encoding="utf-8") as handle:
        reports = list(csv.DictReader(handle))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fields = ["document_id", "report_year", "reporting_currency", "unit_scale", "mixed_currency", "notes"]
    with OUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for report in reports:
            writer.writerow({
                "document_id": report["document_id"],
                "report_year": report["report_year"],
                "reporting_currency": "",
                "unit_scale": "",
                "mixed_currency": "",
                "notes": "",
            })

    print(f"Wrote manual audit template to {OUT}")


if __name__ == "__main__":
    main()



