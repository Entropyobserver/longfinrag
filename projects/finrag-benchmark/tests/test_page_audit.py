"""Focused checks for script 02; all generated files stay in a temporary directory."""

import csv
import hashlib
import io
import json
import runpy
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import pymupdf

PROJECT = Path(__file__).resolve().parents[1]
SCRIPT = PROJECT / "scripts/01_data_preparation/00_pdf_extraction/01_audit/02_audit_pages.py"
CLASSIFIER = SCRIPT.with_name("03_classify_pages.py")


class PageAuditTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.api = runpy.run_path(str(SCRIPT))
        self.main = self.api["main"]
        self.main.__globals__["WORKSPACE"] = self.root
        self.pdf = self.root / "sample.pdf"
        with pymupdf.open() as doc:
            doc.new_page().insert_text((72, 72), "Revenue 120.5 98.3 87.1")
            doc.new_page()
            doc.save(str(self.pdf))
        self.report = {
            "document_id": "sample", "report_year": "2024", "pdf_path": "sample.pdf",
            "sha256": hashlib.sha256(self.pdf.read_bytes()).hexdigest(),
            "page_count": "2", "status": "ok",
        }
        self.inventory = self.root / "inventory.csv"
        self.output = self.root / "audit.csv"
        self.output.write_bytes(b"previous output")
        self.save_inventory([self.report])

    def save_inventory(self, reports):
        with self.inventory.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=reports[0].keys())
            writer.writeheader()
            writer.writerows(reports)

    def rejected(self):
        previous = self.output.read_bytes()
        with self.assertRaises((ValueError, OSError, RuntimeError)) as caught:
            self.main(self.inventory, self.output)
        self.assertEqual(self.output.read_bytes(), previous)
        return str(caught.exception)

    def test_numeric_count(self):
        for text, expected in [
            ("Revenue 120.5 98.3 87.1", 3), ("2024 2023 2022", 3),
            ("12.5\n13.1\n14.0", 3), ("-12.5 3.2%", 2),
            ("1,234.56", 1), ("1 234 567", 3), ("", 0),
        ]:
            with self.subTest(text=text):
                self.assertEqual(self.api["numeric_count"](text), expected)

    def test_success_and_classifier_compatibility(self):
        with redirect_stdout(io.StringIO()):
            self.main(self.inventory, self.output)
        with self.output.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([r["page"] for r in rows], ["1", "2"])
        self.assertEqual(rows[0]["numeric_token_count"], "3")
        self.assertTrue(all(r["sha256"] == self.report["sha256"] for r in rows))
        self.assertEqual([r["table_candidate_count"] for r in rows], ["0", "0"])
        classifier = runpy.run_path(str(CLASSIFIER))["main"]
        target = self.root / "classification.csv"
        classifier.__globals__.update(AUDIT=self.output, OUT=target,
                                      LAYOUT_BLOCKS=self.root / "absent.jsonl")
        with redirect_stdout(io.StringIO()):
            classifier()
        with target.open(newline="") as stream:
            classified = list(csv.DictReader(stream))
        self.assertEqual([r["sha256"] for r in classified], [self.report["sha256"]] * 2)
        self.assertEqual([r["table_candidate_bboxes"] for r in classified], ["[]", "[]"])
        self.assertTrue(all(r["table_detection_method"] == "pymupdf.find_tables:lines"
                            for r in classified))

    def test_ruled_table_has_candidate_position(self):
        with pymupdf.open() as doc:
            page = doc.new_page()
            for x in (50, 150, 250):
                page.draw_line((x, 50), (x, 140))
            for y in (50, 80, 110, 140):
                page.draw_line((50, y), (250, y))
            for row, values in enumerate((("Year", "Revenue"), ("2024", "100"), ("2023", "90"))):
                for col, value in enumerate(values):
                    page.insert_text((60 + col * 100, 70 + row * 30), value)
            result = self.api["inspect_page"](page)
            self.assertEqual(result["table_candidate_count"], 1)
            self.assertEqual(json.loads(result["table_candidate_bboxes"]), [[50, 50, 250, 140]])

    def test_table_detection_failure_keeps_previous_output(self):
        with patch.object(pymupdf.Page, "find_tables", side_effect=RuntimeError("table detection failed")):
            self.assertIn("table detection failed", self.rejected())

    def test_hash_errors_are_collected(self):
        self.save_inventory([dict(self.report, document_id=id_, sha256="0" * 64)
                             for id_ in ("one", "two")])
        message = self.rejected()
        self.assertIn("one:", message)
        self.assertIn("two:", message)

    def test_page_count_mismatch(self):
        self.save_inventory([dict(self.report, page_count="3")])
        self.assertIn("page count", self.rejected())

    def test_old_inventory_needs_hash(self):
        old = dict(self.report)
        del old["sha256"]
        self.save_inventory([old])
        self.assertIn("Run script 01 first", self.rejected())

    def test_page_error_keeps_previous_output(self):
        with patch.dict(self.main.__globals__, inspect_page=lambda page: 1 / 0):
            message = self.rejected()
        self.assertIn("page 1", message)
        self.assertIn("page 2", message)

    def test_interrupted_write_keeps_previous_output(self):
        with patch.object(csv.DictWriter, "writerows", side_effect=OSError("disk write failed")):
            self.rejected()
        self.assertEqual(sorted(p.name for p in self.root.iterdir()),
                         ["audit.csv", "inventory.csv", "sample.pdf"])


if __name__ == "__main__":
    unittest.main()
