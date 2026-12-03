"""Check the small financial-extraction prototype without touching its inputs."""

import contextlib
import csv
import io
import json
import runpy
import tempfile
import unittest
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
MODULE = runpy.run_path(str(PROJECT / "scripts/01_data_preparation/02_information_extraction/01_extract_financial_facts.py"))
INCOME = ("Equinor recorded a net income result of USD 8,829 million for the full year of 2024, "
          "and earnings per share of USD 3.12, down from USD 11,904 million and USD 3.93, "
          "respectively, achieved in the higher pricing environment of 2023.")
CASH = "Cash flow from operations after taxes paid totalled USD 17.9 billion for 2024"


class ExtractionTests(unittest.TestCase):
    def test_income_and_comparative_period(self):
        facts = MODULE["extract_facts"](INCOME)
        self.assertEqual([(r["metric"], r["period_year"], r["value"], r["scale"]) for r in facts], [
            ("net_income", 2024, "8829", "million"),
            ("earnings_per_share", 2024, "3.12", "one"),
            ("net_income", 2023, "11904", "million"),
            ("earnings_per_share", 2023, "3.93", "one"),
        ])
        self.assertTrue(all(r["evidence_quote"] in INCOME for r in facts))
        self.assertEqual(facts[1]["unit"], "USD/share")

    def test_cash_flow_qualifier(self):
        fact, = MODULE["extract_facts"](CASH)
        self.assertEqual((fact["metric"], fact["value"], fact["scale"]),
                         ("cash_flow_from_operations_after_taxes_paid", "17.9", "billion"))

    def test_no_guessing_from_numbers_alone(self):
        self.assertEqual(MODULE["extract_facts"]("Revenue 2024 2023 8829 11904"), [])

    def test_company_metadata_and_failure_protection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            units, manifest, examples, output = [root / n for n in
                ("units.jsonl", "manifest.csv", "examples.json", "facts.jsonl")]
            row = dict(unit_id="sample", document_id="doc", report_year=2025, page=7, text=CASH)
            units.write_text(json.dumps(row) + "\n", encoding="utf-8")
            manifest.write_text("document_id,company\ndoc,Example Company\n", encoding="utf-8")
            examples.write_text('["sample"]', encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                MODULE["run"](units, manifest, examples, output)
            fact = json.loads(output.read_text())
            self.assertEqual((fact["company"], fact["report_year"], fact["period_year"]),
                             ("Example Company", 2025, 2024))
            before = output.read_bytes()
            row["text"] = "No supported financial statement."
            units.write_text(json.dumps(row), encoding="utf-8")
            with self.assertRaises(ValueError):
                MODULE["run"](units, manifest, examples, output)
            self.assertEqual(output.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
