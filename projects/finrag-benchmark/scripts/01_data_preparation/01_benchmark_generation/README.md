# LongFinRAG Benchmark Pipeline

This directory contains the ten scripts used by the current benchmark workflow.
Historical scripts are kept in `_archive/` only for provenance and are not run.

Historical result files are stored under
`results/01_data_preparation/01_benchmark_generation/_archive/`. They are not
inputs to the active pipeline.

## Input And Output Map

| Step | Script | Input | Output | Purpose |
|---|---|---|---|---|
| 01 | `01_select_evidence_for_qa.py` | `data/01_data_preparation/00_pdf_extraction/05_indexing/rag_units.jsonl` | `results/01_data_preparation/01_benchmark_generation/01_evidence_selection/selected_evidence_units.jsonl` | Select evidence according to year and question-type quotas. |
| 02 | `02_generate_qa_draft.py` | `01_evidence_selection/selected_evidence_units.jsonl` | `results/01_data_preparation/01_benchmark_generation/02_qa_draft/qa_draft.jsonl` | Generate draft QA items from selected evidence. |
| 03 | `03_add_hard_negatives.py` | `02_qa_draft/qa_draft.jsonl`; `rag_units.jsonl` | `results/01_data_preparation/01_benchmark_generation/03_hard_negatives/qa_with_hard_negatives.jsonl` | Add plausible but non-supporting evidence. |
| 04 | `04_auto_rewrite_benchmark.py` | `03_hard_negatives/qa_with_hard_negatives.jsonl` | `results/01_data_preparation/01_benchmark_generation/04_auto_rewrite/benchmark_auto_revised.jsonl` | Apply deterministic wording cleanup and metadata normalization. |
| 05 | `05_build_final_clean_benchmark.py` | `04_auto_rewrite/benchmark_auto_revised.jsonl`; PDFs; `rag_units.jsonl` | `results/01_data_preparation/01_benchmark_generation/05_final/benchmark_final.jsonl` | Build the initial 720-item candidate and structural audit files. |
| 06 | `06_run_strict_replacement_pipeline.py` | `benchmark_clean_521.jsonl`; `strict_replacement_simple_checked_filled.csv`; `strict_replacement_multihop_checked_filled.csv`; `rag_units.jsonl` | `results/01_data_preparation/01_benchmark_generation/08_strict_gold_replacement/benchmark_gold_720.jsonl` | Merge 521 accepted items with 199 reviewed strict replacements. |
| 07 | `07_rebuild_after_qa_audit.py` | `08_strict_gold_replacement/benchmark_gold_720.jsonl`; `09_qa_reliability/qa_iaa_adjudicated.csv`; `rag_units.jsonl` | `10_qa_audit_replacement/benchmark_repaired_720.jsonl`; `benchmark_repair_audit.json` | Replace adjudicated failures, remove page leakage and generic templates, rebuild visual and multi-hop items, repair hard negatives, and run strict validation. |
| 08 | `08_prepare_qa_reliability.py` | `10_qa_audit_replacement/benchmark_candidate_720.jsonl` | `10_qa_audit_replacement/qa_iaa_sample_100.csv`; `qa_iaa_summary.json` | Check the stratified 100-item sample against the final benchmark and compute IAA from the two completed annotation files. |
| 09 | `09_repair_final_qa_audit_items.py` | `10_qa_audit_replacement/benchmark_repaired_720.jsonl`; two completed IAA label files | `10_qa_audit_replacement/benchmark_repaired_720_v2.jsonl`; `qa_problem_12_repair_log.csv`; `qa_problem_12_followup_review.csv`; `benchmark_repair_v2_summary.json` | Apply targeted repairs to the 12 items both annotators marked not usable and write a follow-up review sheet. |
| 10 | `10_replace_remaining_table_grounded_items.py` | `10_qa_audit_replacement/benchmark_repaired_720_v2.jsonl`; `rag_units.jsonl` | `10_qa_audit_replacement/benchmark_repaired_720_v3.jsonl`; `qa_problem_2_table_replacement_log.csv`; `qa_problem_2_table_followup_review.csv`; `benchmark_repair_v3_summary.json` | Replace the two remaining table-grounded type mismatches with unused same-year table evidence. |

## Current Experiment Input

Use:

```text
results/01_data_preparation/01_benchmark_generation/10_qa_audit_replacement/benchmark_candidate_720.jsonl
```

This file is the cleaned copy of the final targeted-repair candidate. It contains
720 items that passed structural and targeted semantic checks.
The 100-item reliability audit is complete. `qa_iaa_summary.json` verifies that
the reliability sample matches the repaired benchmark text/evidence fields and
reports raw agreement, Cohen's kappa and Gwet's AC1.

Older `benchmark_repaired_720*` files are repair-history artifacts archived under
`10_qa_audit_replacement/_archive/2026-08-14_repair_history/`.

## Active Result Files

The active result folders contain only main pipeline artifacts and required review
inputs. Summary copies, superseded candidates, old IAA files and the retired HTML
review workspace are archived.

| Folder | Active files |
|---|---|
| `01_evidence_selection` | `selected_evidence_units.jsonl` |
| `02_qa_draft` | `qa_draft.jsonl` |
| `03_hard_negatives` | `qa_with_hard_negatives.jsonl` |
| `04_auto_rewrite` | `benchmark_auto_revised.jsonl` |
| `05_final` | `benchmark_final.jsonl` |
| `08_strict_gold_replacement` | `benchmark_clean_521.jsonl`, two checked replacement CSV files, `benchmark_gold_720.jsonl` |
| `09_qa_reliability` | `qa_annotation_guideline_bilingual.md`, `qa_iaa_adjudicated.csv` |
| `10_qa_audit_replacement` | `benchmark_candidate_720.jsonl`, `benchmark_candidate_720_summary.json`, 100-item IAA sample, two annotator label files, completed IAA summary, and combined targeted repair log |

## How To Run

Full automatic draft construction:

```powershell
python scripts/01_data_preparation/01_benchmark_generation/01_select_evidence_for_qa.py
python scripts/01_data_preparation/01_benchmark_generation/02_generate_qa_draft.py
python scripts/01_data_preparation/01_benchmark_generation/03_add_hard_negatives.py
python scripts/01_data_preparation/01_benchmark_generation/04_auto_rewrite_benchmark.py
python scripts/01_data_preparation/01_benchmark_generation/05_build_final_clean_benchmark.py
```

Review-aware finalization:

```powershell
python scripts/01_data_preparation/01_benchmark_generation/06_run_strict_replacement_pipeline.py
python scripts/01_data_preparation/01_benchmark_generation/07_rebuild_after_qa_audit.py
python scripts/01_data_preparation/01_benchmark_generation/08_prepare_qa_reliability.py
python scripts/01_data_preparation/01_benchmark_generation/09_repair_final_qa_audit_items.py
python scripts/01_data_preparation/01_benchmark_generation/10_replace_remaining_table_grounded_items.py
```

Step 06 requires completed replacement-review CSV files. Step 07 uses the completed
adjudication file from the earlier audit. Step 08 checks that the reliability sample
matches the repaired benchmark, compares the sample against the pre-repair intermediate
benchmark for provenance, and computes agreement when the two completed annotation
files are present. Step 09 writes targeted repairs for the 12 items both annotators
marked not usable. Step 10 replaces the two remaining table-grounded type mismatches
after follow-up review. Human decisions are inputs and are not silently regenerated
by the scripts.

## Target Counts

| Question type | Count |
|---|---:|
| `text_direct_factual` | 90 |
| `numerical_extraction` | 90 |
| `definition_policy` | 60 |
| `causal_explanatory` | 75 |
| `temporal_year_specific` | 75 |
| `table_grounded` | 90 |
| `multi_hop_cross_section` | 90 |
| `visual_chart_layout` | 90 |
| `unanswerable_insufficient` | 60 |
| **Total** | **720** |
