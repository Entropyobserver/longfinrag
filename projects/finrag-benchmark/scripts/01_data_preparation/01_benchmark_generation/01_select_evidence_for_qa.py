"""Select evidence units for LongFinRAG v2 QA drafting."""

from __future__ import annotations

import json
import re
import csv
import math
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
RAG_UNITS = ROOT.parents[1] / "data" / "01_data_preparation" / "00_pdf_extraction" / "05_indexing" / "rag_units.jsonl"
PDF_INVENTORY = ROOT / "results" / "01_data_preparation" / "00_pdf_extraction" / "01_audit" / "pdf_inventory.csv"
OUT_DIR = ROOT / "results" / "01_data_preparation" / "01_benchmark_generation" / "01_evidence_selection"
OUT = OUT_DIR / "selected_evidence_units.jsonl"
SUMMARY = OUT_DIR / "evidence_selection_summary.json"
SUITABILITY_AUDIT_SAMPLE = OUT_DIR / "evidence_suitability_audit_sample_100.csv"

TARGET_TOTAL = 720
MIN_YEAR_QUOTA = 30
TYPE_QUOTAS = {
    "text_direct_factual": 90,
    "numerical_extraction": 90,
    "definition_policy": 60,
    "causal_explanatory": 75,
    "temporal_year_specific": 75,
    "table_grounded": 90,
    "multi_hop_cross_section": 90,
    "visual_chart_layout": 90,
    "unanswerable_insufficient": 60,
}
EVIDENCE_SUITABILITY_SAMPLE_SIZE = 100

FINANCIAL_TERMS = (
    "revenue", "income", "cash flow", "dividend", "roace", "debt", "cost",
    "production", "reserves", "assets", "tax", "earnings", "capex",
)
DEFINITION_TERMS = (
    "defined as", "means", "refers to", "is calculated", "we define",
    "policy", "ifrs", "ias", "non-gaap", "target", "principle",
)
CAUSE_TERMS = (
    "due to", "driven by", "mainly due", "because", "resulted from",
    "as a result", "offset by", "caused by", "reflecting",
)
VISUAL_TERMS = ("chart", "graph", "map", "figure", "shows", "illustration")
TOPIC_TERMS = {
    "production": ("production", "volumes", "mboe", "boe", "barrels", "field", "reserves"),
    "reserves": ("reserves", "proved", "undeveloped", "developed", "boe"),
    "revenue_income": ("revenue", "revenues", "income", "earnings", "profit", "loss"),
    "cash_flow": ("cash flow", "cash flows", "liquidity", "working capital"),
    "tax": ("tax", "taxation", "income tax", "deferred tax"),
    "impairment": ("impairment", "write-down", "recoverable", "carrying amount"),
    "debt_finance": ("debt", "borrowings", "interest rate", "financial risk", "liquidity risk"),
    "shares_dividend": ("shares", "shareholders", "dividend", "share price", "earnings per share"),
    "climate_emissions": ("emissions", "co2", "climate", "carbon", "greenhouse"),
    "governance": ("board", "committee", "corporate assembly", "governance", "agm"),
}
NOISE_TERMS = (
    "equivalent measurements are based upon",
    "cross reference to form 20-f",
    "identity of directors",
    "offer statistics and expected timetable",
    "table of contents",
    "contents",
    "business address",
    "exact name of registrant",
    "box ",
    "telephone:",
    "www.",
    "statements on this report",
    "forward-looking statements",
    "report of independent registered public accounting firm",
    "internal control over financial reporting",
    "management's assessment of internal control",
    "basis for our opinion",
    "critical audit matter",
    "basis for preparation governance strategy",
    "our performance operational performance",
    "general disclosures basis for preparation",
    "notes to the consolidated financial statements",
    "note 1. organisation",
)


def read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def read_page_counts(years_available: list[int]) -> dict[int, int]:
    if PDF_INVENTORY.exists():
        with PDF_INVENTORY.open("r", encoding="utf-8-sig", newline="") as handle:
            rows = csv.DictReader(handle)
            return {
                int(row["report_year"]): int(row["page_count"])
                for row in rows
                if int(row["report_year"]) in years_available
            }
    return {year: 1 for year in years_available}


def distribute_integer_total(weights: dict[int, int], total: int, minimum: int = 0) -> dict[int, int]:
    base = {key: minimum for key in weights}
    remaining = total - sum(base.values())
    if remaining < 0:
        raise ValueError("Minimum quota is larger than target total.")

    weight_total = sum(weights.values())
    exact = {key: remaining * value / weight_total for key, value in weights.items()}
    allocation = {key: base[key] + math.floor(value) for key, value in exact.items()}
    leftover = total - sum(allocation.values())
    ranked = sorted(weights, key=lambda key: exact[key] - math.floor(exact[key]), reverse=True)
    for key in ranked[:leftover]:
        allocation[key] += 1
    return allocation


def allocate_year_type_quotas(year_quotas: dict[int, int]) -> dict[int, dict[str, int]]:
    exact: dict[tuple[int, str], float] = {}
    matrix: dict[int, dict[str, int]] = {year: {} for year in year_quotas}

    for year, year_total in year_quotas.items():
        for kind, type_total in TYPE_QUOTAS.items():
            value = year_total * type_total / TARGET_TOTAL
            exact[(year, kind)] = value
            matrix[year][kind] = math.floor(value)

    row_remaining = {year: year_quotas[year] - sum(matrix[year].values()) for year in year_quotas}
    col_remaining = {
        kind: TYPE_QUOTAS[kind] - sum(matrix[year][kind] for year in year_quotas)
        for kind in TYPE_QUOTAS
    }

    cells = sorted(
        exact,
        key=lambda cell: exact[cell] - math.floor(exact[cell]),
        reverse=True,
    )
    while sum(row_remaining.values()) > 0:
        changed = False
        for year, kind in cells:
            if row_remaining[year] > 0 and col_remaining[kind] > 0:
                matrix[year][kind] += 1
                row_remaining[year] -= 1
                col_remaining[kind] -= 1
                changed = True
                if sum(row_remaining.values()) == 0:
                    break
        if not changed:
            raise RuntimeError("Could not allocate year/type quota matrix.")

    return matrix


def numbers(text: str) -> list[str]:
    return re.findall(r"\(?\d[\d,]*(?:\.\d+)?%?\)?", text)


def meaningful_numbers(text: str) -> list[str]:
    bad_near = re.compile(
        r"\b(?:item|note|section|page|chapter|exhibit)\s+\d|"
        r"\b\d+(?:\.\d+){2,}\b|"
        r"\b20-f\b",
        re.I,
    )
    values = []
    for match in re.finditer(r"\(?\d[\d,]*(?:\.\d+)?%?\)?", text):
        window = text[max(0, match.start() - 35):match.end() + 45]
        value = match.group(0).strip("()")
        if bad_near.search(window):
            continue
        if value in {"0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "20"} and not any(
            unit in window.lower() for unit in ("%", "nok", "usd", "million", "billion", "boe", "shares", "employees", "countries")
        ):
            continue
        values.append(match.group(0))
    return values


def years(text: str) -> set[int]:
    return {int(y) for y in re.findall(r"\b(20[1-2]\d|2010)\b", text)}


def clean_text(unit: dict) -> str:
    return (unit.get("text") or unit.get("retrieval_text") or "").strip()


def is_good_text(unit: dict) -> bool:
    text = clean_text(unit)
    lower = text.lower()
    page_type = unit.get("metadata", {}).get("page_type", "")
    if page_type in {"front_matter", "cross_reference", "cover_or_contact"}:
        return False
    if any(term in lower for term in NOISE_TERMS):
        return False
    if re.search(r"(?:\d+\.\d+\.?){3,}", lower):
        return False
    if len(re.findall(r"\b\d+\.\d+(?:\.\d+)*\b", lower)) >= 6:
        return False
    if len(re.findall(r"\bitem\s+\d+[a-z]?\b", lower)) >= 3:
        return False
    if len(text) < 120:
        return False
    return unit.get("object_type") in {"paragraph", "table"}


def is_good_numeric(unit: dict) -> bool:
    text = clean_text(unit)
    lower = text.lower()
    if not is_good_text(unit):
        return False
    if not meaningful_numbers(text):
        return False
    return any(term in lower for term in FINANCIAL_TERMS) or any(
        unit_word in lower for unit_word in ("nok", "usd", "%", "million", "billion", "boe", "shares")
    )


def is_good_table(unit: dict) -> bool:
    text = clean_text(unit)
    lower = text.lower()
    if not is_good_numeric(unit):
        return False
    if unit.get("object_type") != "table" and "table" not in str(unit.get("metadata", {}).get("page_type", "")).lower():
        return False
    return len(meaningful_numbers(text)) >= 3 and not re.search(r"\bitem\s+\d+[a-z]?\b", lower)


def is_good_visual(unit: dict) -> bool:
    text = clean_text(unit)
    lower = text.lower()
    page_type = unit.get("metadata", {}).get("page_type", "")
    if not is_good_text(unit):
        return False
    if page_type != "figure_or_chart_candidate":
        return False
    if any(term in lower for term in ("business address", "telephone", "www.", "box ", "statements on this report")):
        return False
    return any(term in lower for term in VISUAL_TERMS) or len(meaningful_numbers(text)) >= 5


def is_visual_page_text(unit: dict) -> bool:
    text = clean_text(unit)
    lower = text.lower()
    page_type = unit.get("metadata", {}).get("page_type", "")
    if page_type != "figure_or_chart_candidate":
        return False
    if unit.get("object_type") not in {"paragraph", "table"}:
        return False
    if len(text) < 40:
        return False
    if any(term in lower for term in ("business address", "telephone", "www.", "box ", "statements on this report")):
        return False
    return True


def is_visual_fallback_text(unit: dict) -> bool:
    text = clean_text(unit)
    lower = text.lower()
    page_type = unit.get("metadata", {}).get("page_type", "")
    if page_type not in {"mixed_layout", "table_heavy", "numeric_heavy"}:
        return False
    if not is_good_text(unit):
        return False
    if any(term in lower for term in ("business address", "telephone", "www.", "cross reference", "table of contents")):
        return False
    return any(term in lower for term in VISUAL_TERMS) or len(meaningful_numbers(text)) >= 8


def score(unit: dict, kind: str) -> int:
    text = clean_text(unit).lower()
    page_type = unit.get("metadata", {}).get("page_type", "")
    n_nums = len(numbers(text))
    n_years = len(years(text))
    value = min(len(text), 1200) // 80

    if kind == "text_direct_factual":
        return value + (unit.get("object_type") == "paragraph") * 5 - min(n_nums, 8)
    if kind == "numerical_extraction":
        return len(meaningful_numbers(text)) * 5 + sum(term in text for term in FINANCIAL_TERMS) * 8 + n_years - ("section" in text) * 5
    if kind == "definition_policy":
        return sum(term in text for term in DEFINITION_TERMS) * 8 + value
    if kind == "causal_explanatory":
        return sum(term in text for term in CAUSE_TERMS) * 8 + value
    if kind == "temporal_year_specific":
        return n_years * 8 + n_nums * 2 + sum(term in text for term in FINANCIAL_TERMS) * 2
    if kind == "table_grounded":
        return (unit.get("object_type") == "table") * 30 + len(meaningful_numbers(text)) * 4 + ("table" in page_type) * 8 + sum(term in text for term in FINANCIAL_TERMS) * 4
    if kind == "multi_hop_cross_section":
        return value + sum(term in text for term in FINANCIAL_TERMS) * 3 + n_years
    if kind == "visual_chart_layout":
        return ("figure" in page_type or "chart" in page_type) * 30 + sum(term in text for term in VISUAL_TERMS) * 8 + len(meaningful_numbers(text))
    return 0


def topic_label(text: str) -> str:
    lower = text.lower()
    best = ("general", 0)
    for label, terms in TOPIC_TERMS.items():
        value = sum(1 for term in terms if term in lower)
        if value > best[1]:
            best = (label, value)
    return best[0] if best[1] >= 2 else "general"


def topic_words(text: str) -> set[str]:
    stop = {
        "the", "and", "for", "with", "from", "that", "this", "were", "was",
        "are", "our", "their", "there", "into", "after", "before", "during",
        "statoil", "equinor", "annual", "report", "year", "ended",
        "december", "company", "group", "section", "note",
    }
    return {
        word
        for word in re.findall(r"[a-z][a-z'-]{3,}", text.lower())
        if word not in stop
    }


def multi_hop_pairs(candidates: list[dict], quota: int) -> list[list[dict]]:
    by_topic: dict[str, list[dict]] = defaultdict(list)
    for unit in candidates:
        label = topic_label(clean_text(unit))
        if label != "general":
            by_topic[label].append(unit)

    scored_pairs: list[tuple[int, list[dict]]] = []
    for label, group in by_topic.items():
        ranked = sorted(group, key=lambda u: score(u, "multi_hop_cross_section"), reverse=True)[:40]
        for i, left in enumerate(ranked):
            left_words = topic_words(clean_text(left))
            for right in ranked[i + 1:]:
                if left.get("page") == right.get("page"):
                    continue
                right_words = topic_words(clean_text(right))
                overlap = len(left_words & right_words)
                if overlap < 4:
                    continue
                distance = abs(int(left.get("page", 0)) - int(right.get("page", 0)))
                value = overlap * 10 + min(distance, 25) + score(left, "multi_hop_cross_section") + score(right, "multi_hop_cross_section")
                scored_pairs.append((value, [left, right]))

    selected: list[list[dict]] = []
    used: set[str] = set()
    for _, pair in sorted(scored_pairs, key=lambda item: item[0], reverse=True):
        ids = {unit["unit_id"] for unit in pair}
        if ids & used:
            continue
        selected.append(pair)
        used.update(ids)
        if len(selected) == quota:
            return selected

    for _, pair in sorted(scored_pairs, key=lambda item: item[0], reverse=True):
        selected.append(pair)
        if len(selected) == quota:
            break
    return selected


def evidence_row(selection_id: str, kind: str, units: list[dict]) -> dict:
    first = units[0] if units else {}
    return {
        "selection_id": selection_id,
        "report_year": first.get("report_year"),
        "document_id": first.get("document_id"),
        "target_question_type": kind,
        "evidence": [
            {
                "unit_id": u.get("unit_id"),
                "object_id": u.get("source_object_id", u.get("unit_id")),
                "page": u.get("page"),
                "object_type": u.get("object_type"),
                "page_type": u.get("metadata", {}).get("page_type"),
                "text": clean_text(u),
            }
            for u in units
        ],
    }


def select_for_year(year: int, units: list[dict], quotas: dict[str, int]) -> list[dict]:
    selected: list[dict] = []
    used: set[str] = set()

    for kind, quota in quotas.items():
        if kind == "unanswerable_insufficient":
            for i in range(quota):
                selected.append({
                    "selection_id": f"equinor_{year}_{kind}_{i + 1:03d}",
                    "report_year": year,
                    "document_id": f"equinor_{year}_annual_report",
                    "target_question_type": kind,
                    "evidence": [],
                })
            continue

        if kind == "multi_hop_cross_section":
            candidates = [u for u in units if is_good_text(u)]
            pairs = multi_hop_pairs(candidates, quota)
            for i, pair in enumerate(pairs):
                selected.append(evidence_row(f"equinor_{year}_{kind}_{i + 1:03d}", kind, pair))
            continue

        if kind == "numerical_extraction":
            candidates = [u for u in units if is_good_numeric(u) and u.get("unit_id") not in used]
        elif kind == "table_grounded":
            candidates = [u for u in units if is_good_table(u) and u.get("unit_id") not in used]
        elif kind == "visual_chart_layout":
            candidates = [u for u in units if is_good_visual(u) and u.get("unit_id") not in used]
            if len(candidates) < quota:
                reused = [u for u in units if is_good_visual(u) or is_visual_page_text(u)]
                seen_ids = {u.get("unit_id") for u in candidates}
                candidates.extend(u for u in reused if u.get("unit_id") not in seen_ids)
            if len(candidates) < quota:
                fallback = [u for u in units if is_visual_fallback_text(u)]
                seen_ids = {u.get("unit_id") for u in candidates}
                candidates.extend(u for u in fallback if u.get("unit_id") not in seen_ids)
        else:
            candidates = [u for u in units if is_good_text(u) and u.get("unit_id") not in used]
        candidates = sorted(candidates, key=lambda u: score(u, kind), reverse=True)

        for i, unit in enumerate(candidates[:quota]):
            used.add(unit["unit_id"])
            selected.append(evidence_row(f"equinor_{year}_{kind}_{i + 1:03d}", kind, [unit]))

    return selected


def row_text(row: dict) -> str:
    return " ".join(e.get("text", "") for e in row.get("evidence", []))


def row_pages(row: dict) -> set[int]:
    pages = set()
    for evidence in row.get("evidence", []):
        page = evidence.get("page")
        if page is not None:
            pages.add(int(page))
    return pages


def row_has_table_signal(row: dict) -> bool:
    for evidence in row.get("evidence", []):
        if evidence.get("object_type") == "table":
            return True
        if "table" in str(evidence.get("page_type", "")).lower():
            return True
    return False


def row_has_visual_signal(row: dict) -> bool:
    text = row_text(row).lower()
    return any(
        evidence.get("page_type") == "figure_or_chart_candidate"
        for evidence in row.get("evidence", [])
    ) or any(term in text for term in VISUAL_TERMS) or len(meaningful_numbers(text)) >= 5


def type_signal(row: dict) -> bool:
    kind = row["target_question_type"]
    text = row_text(row)
    lower = text.lower()
    evidence = row.get("evidence", [])

    if kind == "unanswerable_insufficient":
        return not evidence
    if not evidence:
        return False
    if kind == "text_direct_factual":
        return len(text) >= 120
    if kind == "numerical_extraction":
        return bool(meaningful_numbers(text))
    if kind == "definition_policy":
        return any(term in lower for term in DEFINITION_TERMS)
    if kind == "causal_explanatory":
        return any(term in lower for term in CAUSE_TERMS)
    if kind == "temporal_year_specific":
        return bool(years(text) or meaningful_numbers(text))
    if kind == "table_grounded":
        return row_has_table_signal(row) and len(meaningful_numbers(text)) >= 3
    if kind == "multi_hop_cross_section":
        return len(evidence) >= 2 and len(row_pages(row)) >= 2
    if kind == "visual_chart_layout":
        return row_has_visual_signal(row)
    return False


def evidence_selection_audit(units: list[dict], rows: list[dict], years_available: list[int], quota_matrix: dict[int, dict[str, int]]) -> dict:
    selected_evidence = [e for row in rows for e in row.get("evidence", [])]
    selected_by_year_type = Counter((row["report_year"], row["target_question_type"]) for row in rows)
    expected_by_year_type = {
        (year, kind): quota_matrix[year][kind]
        for year in years_available
        for kind in TYPE_QUOTAS
    }
    mismatched_cells = {
        f"{year}:{kind}": {
            "expected": expected,
            "actual": selected_by_year_type[(year, kind)],
        }
        for (year, kind), expected in expected_by_year_type.items()
        if selected_by_year_type[(year, kind)] != expected
    }

    type_signal_counts = {}
    for kind in TYPE_QUOTAS:
        group = [row for row in rows if row["target_question_type"] == kind]
        passed = sum(1 for row in group if type_signal(row))
        type_signal_counts[kind] = {
            "rows": len(group),
            "signal_pass": passed,
            "signal_fail": len(group) - passed,
        }

    traceability_issues = []
    for row in rows:
        if row["target_question_type"] == "unanswerable_insufficient":
            if row.get("evidence"):
                traceability_issues.append(f"{row['selection_id']}: unanswerable row has evidence")
            continue
        if not row.get("evidence"):
            traceability_issues.append(f"{row['selection_id']}: answerable row has no evidence")
            continue
        for index, evidence in enumerate(row["evidence"]):
            missing = [
                field
                for field in ("unit_id", "object_id", "page", "object_type", "page_type", "text")
                if evidence.get(field) in (None, "")
            ]
            if missing:
                traceability_issues.append(f"{row['selection_id']} evidence {index}: missing {','.join(missing)}")

    corpus_object_type_counts = Counter(unit.get("object_type", "unknown") for unit in units)
    corpus_page_type_counts = Counter((unit.get("metadata", {}) or {}).get("page_type", "unknown") for unit in units)
    selected_object_type_counts = Counter(e.get("object_type", "unknown") for e in selected_evidence)
    selected_page_type_counts = Counter(e.get("page_type", "unknown") for e in selected_evidence)

    return {
        "selection_method": "deterministic_quota_controlled_heuristic_scoring",
        "random_sampling": False,
        "quota_checks": {
            "target_total_match": len(rows) == TARGET_TOTAL,
            "all_years_covered": sorted({row["report_year"] for row in rows}) == years_available,
            "all_question_types_covered": sorted({row["target_question_type"] for row in rows}) == sorted(TYPE_QUOTAS),
            "year_type_quota_mismatches": mismatched_cells,
        },
        "traceability": {
            "selected_rows": len(rows),
            "positive_evidence_objects": len(selected_evidence),
            "traceability_issue_count": len(traceability_issues),
            "traceability_issue_examples": traceability_issues[:10],
        },
        "type_signal_coverage": type_signal_counts,
        "corpus_object_type_counts": corpus_object_type_counts,
        "selected_object_type_counts": selected_object_type_counts,
        "corpus_page_type_counts": corpus_page_type_counts,
        "selected_page_type_counts": selected_page_type_counts,
        "coverage_interpretation": (
            "Selected evidence is quota-controlled and intentionally not proportional to the raw corpus. "
            "Tables and figure/chart candidate pages are over-sampled to support numerical, table-grounded, "
            "visual, temporal, and multi-hop question types."
        ),
    }


def allocate_type_sample_counts(total: int) -> dict[str, int]:
    exact = {kind: total * quota / TARGET_TOTAL for kind, quota in TYPE_QUOTAS.items()}
    allocation = {kind: math.floor(value) for kind, value in exact.items()}
    leftover = total - sum(allocation.values())
    ranked = sorted(TYPE_QUOTAS, key=lambda kind: exact[kind] - math.floor(exact[kind]), reverse=True)
    for kind in ranked[:leftover]:
        allocation[kind] += 1
    return allocation


def spread_sample(group: list[dict], n: int) -> list[dict]:
    if n <= 0 or not group:
        return []
    group = sorted(group, key=lambda row: (int(row["report_year"]), row["selection_id"]))
    if len(group) <= n:
        return group
    if n == 1:
        return [group[0]]
    indexes = [round(i * (len(group) - 1) / (n - 1)) for i in range(n)]
    return [group[index] for index in indexes]


def evidence_join(row: dict, field: str) -> str:
    values = []
    for evidence in row.get("evidence", []):
        value = evidence.get(field)
        if value is not None:
            values.append(str(value))
    return "; ".join(values)


def evidence_text_preview(row: dict, limit: int = 1200) -> str:
    text = "\n\n".join(e.get("text", "") for e in row.get("evidence", []))
    text = re.sub(r"\s+", " ", text).strip()
    return text[:limit]


def build_suitability_audit_sample(rows: list[dict]) -> list[dict]:
    counts = allocate_type_sample_counts(EVIDENCE_SUITABILITY_SAMPLE_SIZE)
    sampled: list[dict] = []
    for kind in TYPE_QUOTAS:
        group = [row for row in rows if row["target_question_type"] == kind]
        sampled.extend(spread_sample(group, counts[kind]))

    output = []
    for index, row in enumerate(sorted(sampled, key=lambda item: (item["target_question_type"], int(item["report_year"]), item["selection_id"])), 1):
        output.append({
            "sample_id": f"evidence_audit_{index:03d}",
            "selection_id": row["selection_id"],
            "report_year": row["report_year"],
            "target_question_type": row["target_question_type"],
            "evidence_object_ids": evidence_join(row, "object_id"),
            "evidence_pages": evidence_join(row, "page"),
            "object_types": evidence_join(row, "object_type"),
            "page_types": evidence_join(row, "page_type"),
            "evidence_text": evidence_text_preview(row),
            "self_contained": "",
            "answerable_potential": "",
            "unique_answer_potential": "",
            "type_relevance": "",
            "sufficient_context": "",
            "faithful_numeric_unit_year": "",
            "clean_extraction": "",
            "overall_suitability": "",
            "notes": "",
        })
    return output


def main() -> None:
    if not RAG_UNITS.exists():
        raise FileNotFoundError(f"Missing input: {RAG_UNITS}")

    units = read_jsonl(RAG_UNITS)
    by_year: dict[int, list[dict]] = defaultdict(list)
    for unit in units:
        by_year[int(unit["report_year"])].append(unit)

    years_available = sorted(by_year)
    page_counts = read_page_counts(years_available)
    year_quotas = distribute_integer_total(page_counts, TARGET_TOTAL, minimum=MIN_YEAR_QUOTA)
    quota_matrix = allocate_year_type_quotas(year_quotas)

    rows: list[dict] = []
    for year in years_available:
        rows.extend(select_for_year(year, by_year[year], quota_matrix[year]))

    write_jsonl(OUT, rows)
    suitability_sample = build_suitability_audit_sample(rows)
    write_csv(
        SUITABILITY_AUDIT_SAMPLE,
        suitability_sample,
        [
            "sample_id",
            "selection_id",
            "report_year",
            "target_question_type",
            "evidence_object_ids",
            "evidence_pages",
            "object_types",
            "page_types",
            "evidence_text",
            "self_contained",
            "answerable_potential",
            "unique_answer_potential",
            "type_relevance",
            "sufficient_context",
            "faithful_numeric_unit_year",
            "clean_extraction",
            "overall_suitability",
            "notes",
        ],
    )

    counts = Counter((row["report_year"], row["target_question_type"]) for row in rows)
    summary = {
        "input_units": len(units),
        "selected_evidence": len(rows),
        "target_total": TARGET_TOTAL,
        "min_year_quota": MIN_YEAR_QUOTA,
        "page_counts": page_counts,
        "year_quotas": year_quotas,
        "type_quotas": TYPE_QUOTAS,
        "quota_matrix": quota_matrix,
        "years": years_available,
        "selected_by_year": Counter(row["report_year"] for row in rows),
        "selected_by_type": Counter(row["target_question_type"] for row in rows),
        "coverage": {f"{year}:{kind}": counts[(year, kind)] for year in years_available for kind in TYPE_QUOTAS},
        "selection_audit": evidence_selection_audit(units, rows, years_available, quota_matrix),
        "evidence_suitability_audit": {
            "sample_size": len(suitability_sample),
            "sample_method": "deterministic_stratified_by_question_type_spread_across_years",
            "status": "pending_manual_review",
            "output": str(SUITABILITY_AUDIT_SAMPLE),
            "fields_to_fill": [
                "self_contained",
                "answerable_potential",
                "unique_answer_potential",
                "type_relevance",
                "sufficient_context",
                "faithful_numeric_unit_year",
                "clean_extraction",
                "overall_suitability",
                "notes",
            ],
        },
        "output": str(OUT),
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    SUMMARY.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {len(rows)} selected evidence rows to {OUT}")
    print(f"Wrote {len(suitability_sample)} evidence suitability audit rows to {SUITABILITY_AUDIT_SAMPLE}")
    print(f"Wrote summary to {SUMMARY}")


if __name__ == "__main__":
    main()
