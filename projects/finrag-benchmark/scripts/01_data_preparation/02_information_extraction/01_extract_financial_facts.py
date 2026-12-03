"""Extract a few financial facts from manually selected, existing text units.

A rule-based example, not a general financial extractor. No model or API is used.
"""

import argparse
import csv
import json
import re
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory

PROJECT = Path(__file__).resolve().parents[3]
WORKSPACE = PROJECT.parents[1]
UNITS = WORKSPACE / "data/01_data_preparation/00_pdf_extraction/05_indexing/rag_units.jsonl"
MANIFEST = PROJECT / "release/source_manifest.csv"
EXAMPLES = Path(__file__).with_name("examples.json")
OUTPUT = PROJECT / "results/01_data_preparation/02_information_extraction/financial_facts.jsonl"
AMOUNT = r"(-?\d[\d,]*(?:\.\d+)?)"
INCOME = re.compile(
    r"recorded a net income result of USD " + AMOUNT
    + r" million for the full year of (\d{4}), and earnings per share of USD " + AMOUNT
    + r", down from USD " + AMOUNT + r" million and USD " + AMOUNT
    + r", respectively, achieved in the higher pricing environment of (\d{4})\.",
    re.IGNORECASE,
)
CASH_FLOW = re.compile(
    r"Cash flow from operations after taxes paid totalled USD " + AMOUNT
    + r" billion for (\d{4})", re.IGNORECASE,
)


def extract_facts(text):
    facts = []

    def add(metric, year, value, scale, unit, quote):
        facts.append({
            "metric": metric, "period_year": int(year),
            "value": str(Decimal(value.replace(",", ""))),
            "currency": "USD", "scale": scale, "unit": unit,
            "evidence_quote": quote,
        })

    for match in INCOME.finditer(text):
        income, year, eps, old_income, old_eps, old_year = match.groups()
        for period, net, per_share in ((year, income, eps), (old_year, old_income, old_eps)):
            add("net_income", period, net, "million", "USD", match.group(0))
            add("earnings_per_share", period, per_share, "one", "USD/share", match.group(0))
    for match in CASH_FLOW.finditer(text):
        value, year = match.groups()
        add("cash_flow_from_operations_after_taxes_paid", year, value,
            "billion", "USD", match.group(0))
    return facts


def run(units, manifest, examples, output):
    if output.suffix.lower() != ".jsonl" or output.resolve() in {
        units.resolve(), manifest.resolve(), examples.resolve(),
    }:
        raise ValueError("Choose a separate output JSONL")
    wanted = json.loads(examples.read_text(encoding="utf-8"))
    if not isinstance(wanted, list) or not wanted or not all(isinstance(id_, str) for id_ in wanted):
        raise ValueError("examples.json must contain a nonempty list of unit IDs")
    if len(set(wanted)) != len(wanted):
        raise ValueError("Duplicate example IDs")
    with manifest.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not {"document_id", "company"} <= set(reader.fieldnames or []):
            raise ValueError("The manifest needs document_id and company columns")
        companies = {}
        for row in reader:
            if not row.get("document_id") or not row.get("company") or row["document_id"] in companies:
                raise ValueError("Missing or duplicate document metadata")
            companies[row["document_id"]] = row["company"]

    selected = {}
    with units.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            id_ = row.get("unit_id")
            if id_ in wanted:
                if id_ in selected:
                    raise ValueError(f"Duplicate source unit: {id_}")
                selected[id_] = row
    if missing := set(wanted) - selected.keys():
        raise ValueError(f"Source units not found: {sorted(missing)}")

    results = []
    for id_ in wanted:
        row = selected[id_]
        facts = extract_facts(row["text"])
        if not facts:
            raise ValueError(f"No supported sentence found in {id_}; review the passage")
        for fact in facts:
            results.append({
                "company": companies[row["document_id"]], **fact,
                "document_id": row["document_id"], "report_year": row["report_year"],
                "page": row["page"], "unit_id": id_, "source_text": row["text"],
                "extractor": "financial_examples_v1",
            })
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        pending = Path(tmp) / output.name
        with pending.open("w", encoding="utf-8") as stream:
            for fact in results:
                stream.write(json.dumps(fact, ensure_ascii=False) + "\n")
        pending.replace(output)
    print(f"{len(selected)} source passages -> {len(results)} financial facts: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--units", type=Path, default=UNITS)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--examples", type=Path, default=EXAMPLES)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    try:
        run(args.units, args.manifest, args.examples, args.output)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Extraction not written: {error}\n")
