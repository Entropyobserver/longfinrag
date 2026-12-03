"""Repair the 12 QA items flagged in the repaired-benchmark IAA sample.

This script does not overwrite the previous repaired benchmark. It writes a v2
candidate plus a 12-row follow-up review sheet so the targeted repairs can be
checked before the paper describes them as resolved.
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
BASE_DIR = ROOT / "results" / "01_data_preparation" / "01_benchmark_generation"
IN_BENCHMARK = BASE_DIR / "10_qa_audit_replacement" / "benchmark_repaired_720.jsonl"
ANNOTATOR1 = BASE_DIR / "10_qa_audit_replacement" / "qa_iaa_annotator1_labels.csv"
ANNOTATOR2 = BASE_DIR / "10_qa_audit_replacement" / "qa_iaa_annotator2_labels.csv"
OUT_BENCHMARK = BASE_DIR / "10_qa_audit_replacement" / "benchmark_repaired_720_v2.jsonl"
OUT_LOG = BASE_DIR / "10_qa_audit_replacement" / "qa_problem_12_repair_log.csv"
OUT_REVIEW = BASE_DIR / "10_qa_audit_replacement" / "qa_problem_12_followup_review.csv"
OUT_SUMMARY = BASE_DIR / "10_qa_audit_replacement" / "benchmark_repair_v2_summary.json"


REPAIRS: dict[str, dict[str, str]] = {
    "equinor_2010_strict_multi_fill_075": {
        "question": "What two cost-related changes does the 2010 annual report disclose for depreciation, amortisation and impairment costs and for exploration expenses?",
        "answer": "Depreciation, amortisation and impairment costs decreased by NOK 0.9 billion from 2009 to 2010. Exploration expenses were NOK 10.3 billion in 2010 compared with NOK 11.5 billion in 2009, mainly due to a reduced net impairment effect of capitalised exploration assets, partly offset by higher oil sands delineation drilling, seismic expenditures and pre-sanctioning costs.",
        "repair_action": "rewrote multi-hop question to ask for two disclosed cost changes instead of claiming that one explains the other",
    },
    "equinor_2011_q031": {
        "question": "According to the cash-flow table text in the 2011 annual report, what were Statoil's cash flows used in investing activities in 2011 and 2010?",
        "answer": "Cash flows used in investing activities were NOK 88.7 billion in 2011, compared with NOK 76.5 billion in 2010.",
        "repair_action": "made table-grounded framing explicit",
    },
    "equinor_2012_strict_multi_fill_019": {
        "question": "What does the 2012 annual report disclose about average equity production cost per boe from 2010 to 2012, and what general factors does it identify as influencing operating results?",
        "answer": "Based on equity volumes, the average production cost was NOK 42 per boe in 2012, NOK 42 per boe in 2011 and NOK 38 per boe in 2010. The report also identifies factors influencing operating results, including crude oil and natural gas prices, USD/NOK exchange-rate trends, production volumes, entitlement volumes, reserves, recovery expertise and portfolio changes from acquisitions and disposals.",
        "repair_action": "completed truncated answer and removed over-strong causal wording",
    },
    "equinor_2013_q027": {
        "question": "According to the tax-treatment table text in the 2013 annual report, what treatment applied to losses from onshore activity in Norway against NCS income?",
        "answer": "Fifty percent of losses relating to onshore activity in Norway could be deducted from NCS income. NCS income was subject to the standard 28% income-tax rate, reduced to 27% from 1 January 2014.",
        "repair_action": "made table-grounded framing explicit",
    },
    "equinor_2016_strict_multi_fill_030": {
        "question": "How do two 2016 annual-report disclosures describe the change in liquids and gas production from 2014 to 2015?",
        "answer": "One disclosure states that average daily total production of liquids and gas increased by 4% from 2014 to 2015, mainly due to ramp-up of new fields, increased sales gas and good operational performance, partly offset by expected natural decline and divestments. The table disclosure reports total equity liquids and gas production of 1,971 mboe per day in 2015 and 1,927 mboe per day in 2014.",
        "repair_action": "removed truncated answer fragment and framed the item as two production disclosures",
    },
    "equinor_2017_strict_multi_fill_032": {
        "question": "What separate 2017 annual-report disclosures describe In Amenas and KKD events, and common reasons why proved-reserve estimates change?",
        "answer": "One disclosure states that the In Amenas Gas Compression project came into operation in February 2017 and that the KKD oil-sands divestment to Athabasca Oil Corporation closed on 31 January. Another disclosure states that proved-reserve estimates commonly change because of production-performance revisions, drilling extensions, newly sanctioned discoveries, acquisitions or disposals, and factors such as oil and gas prices.",
        "repair_action": "clarified that the item combines separate cross-section disclosures rather than one causal chain",
    },
    "equinor_2017_q004": {
        "question": "What capabilities did Statoil identify as necessary when pursuing new business opportunities?",
        "answer": "Statoil identified the need to maintain and impart its zero-harm safety culture, identify suitable opportunities, negotiate favourable terms, develop new market opportunities or acquire properties or businesses efficiently, integrate acquired properties or businesses into Statoil's operations, arrange financing if necessary, and comply with legal regulations.",
        "repair_action": "completed truncated bullet-list answer",
    },
    "equinor_2020_q034": {
        "question": "According to the organisational-structure table note in the 2020 annual report, when did Equinor communicate its new corporate organisational structure and when was it scheduled to take effect?",
        "answer": "Equinor communicated the new corporate organisational structure on 16 November 2020, and it was scheduled to take effect on 1 June 2021.",
        "repair_action": "made table/note framing explicit while preserving the supported dates",
    },
    "equinor_2022_strict_multi_fill_084": {
        "question": "What separate 2022 annual-report disclosures describe Oseberg gas phase 2 and Peregrino developments that partly offset lower production elsewhere?",
        "answer": "One disclosure states that Oseberg gas phase 2 and power from shore, where Equinor held 49.30% and was operator, aimed to increase gas production and reduce carbon emissions from the Oseberg field. Another disclosure states that lower production was partly offset by the restart of production at Peregrino in Brazil in July 2022 and the start-up of Peregrino phase 2 in October.",
        "repair_action": "removed misleading explanatory link between unrelated assets and framed the item as cross-section synthesis",
    },
    "equinor_2023_q018": {
        "question": "What event led to recognition of an impairment on Equinor's US North East Coast offshore-wind project?",
        "answer": "Equinor recognised an impairment on the US North East Coast offshore-wind project following the rejection of petitions related to offtake agreements.",
        "repair_action": "removed unrelated Azerbaijan clause from answer",
    },
    "equinor_2024_strict_table_001": {
        "question": "According to the production-volume table text in the 2024 annual report, how did liquid and gas volumes change in 2024 compared with 2023?",
        "answer": "Liquid volumes remained at the same level as in 2023, while gas volumes decreased by 16%.",
        "repair_action": "made table-grounded framing explicit",
    },
    "equinor_2024_q043": {
        "question": "According to the TSR chart described in the 2024 annual report, what total shareholder return and peer-group rank are shown for Equinor?",
        "answer": "The chart shows Equinor ranked tenth with a 2024 total shareholder return of -17.6%, measured in USD.",
        "repair_action": "made visual/chart dependency explicit",
    },
}


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_bad_ids() -> dict[str, dict]:
    labels1 = {row["question_id"]: row for row in csv.DictReader(ANNOTATOR1.open(encoding="utf-8-sig"))}
    labels2 = {row["question_id"]: row for row in csv.DictReader(ANNOTATOR2.open(encoding="utf-8-sig"))}
    bad = {}
    for qid, row1 in labels1.items():
        row2 = labels2.get(qid, {})
        if row1.get("annotator1_decision") == "not_usable" and row2.get("annotator2_decision") == "not_usable":
            bad[qid] = {"annotator1": row1, "annotator2": row2}
    return bad


def main() -> None:
    rows = read_jsonl(IN_BENCHMARK)
    bad = read_bad_ids()
    missing_repairs = sorted(set(bad) - set(REPAIRS))
    extra_repairs = sorted(set(REPAIRS) - {row["question_id"] for row in rows})
    if missing_repairs:
        raise ValueError(f"Missing repair definitions for: {missing_repairs}")
    if extra_repairs:
        raise ValueError(f"Repair IDs not found in benchmark: {extra_repairs}")

    repair_log = []
    review_rows = []
    repaired_count = 0
    for row in rows:
        qid = row["question_id"]
        if qid not in REPAIRS:
            continue
        before_question = row.get("question", "")
        before_answer = row.get("answer", "")
        repair = REPAIRS[qid]
        row["question"] = repair["question"]
        row["answer"] = repair["answer"]
        row["qa_repair_status"] = "targeted_repair_pending_followup_review"
        row["qa_repair_reason"] = repair["repair_action"]
        repaired_count += 1

        label1 = bad.get(qid, {}).get("annotator1", {})
        label2 = bad.get(qid, {}).get("annotator2", {})
        repair_log.append({
            "question_id": qid,
            "question_type": row.get("question_type", ""),
            "report_year": row.get("report_year", ""),
            "before_question": before_question,
            "before_answer": before_answer,
            "after_question": row["question"],
            "after_answer": row["answer"],
            "repair_action": repair["repair_action"],
            "annotator1_notes": label1.get("annotator1_notes", ""),
            "annotator2_notes": label2.get("annotator2_notes", ""),
        })
        review_rows.append({
            "question_id": qid,
            "report_year": row.get("report_year", ""),
            "question_type": row.get("question_type", ""),
            "question": row["question"],
            "answer": row["answer"],
            "evidence_pages": "; ".join(str(e.get("page", "")) for e in row.get("evidence", [])),
            "evidence_object_ids": "; ".join(e.get("object_id", "") for e in row.get("evidence", [])),
            "evidence_text": "\n---\n".join(e.get("text", "") for e in row.get("evidence", [])),
            "repair_action": repair["repair_action"],
            "followup_decision": "",
            "followup_answer_correct": "",
            "followup_evidence_supports": "",
            "followup_question_type_correct": "",
            "followup_notes": "",
        })

    write_jsonl(OUT_BENCHMARK, rows)
    for path, data in [(OUT_LOG, repair_log), (OUT_REVIEW, review_rows)]:
        with path.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0].keys()))
            writer.writeheader()
            writer.writerows(data)

    summary = {
        "input": str(IN_BENCHMARK),
        "output": str(OUT_BENCHMARK),
        "rows": len(rows),
        "targeted_bad_items_from_repaired_iaa": len(bad),
        "targeted_repairs_applied": repaired_count,
        "type_counts": dict(sorted(Counter(row.get("question_type", "") for row in rows).items())),
        "duplicate_ids": len(rows) - len({row.get("question_id") for row in rows}),
        "duplicate_questions": len(rows) - len({row.get("question") for row in rows}),
        "followup_review_csv": str(OUT_REVIEW),
        "repair_log_csv": str(OUT_LOG),
        "status": "targeted_repairs_written_pending_followup_review",
    }
    OUT_SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
