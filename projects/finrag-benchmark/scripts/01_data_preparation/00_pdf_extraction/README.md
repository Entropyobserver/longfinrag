# PDF Extraction Pipeline

This folder contains the PDF extraction stage for the LongFinRAG pipeline.

The code is organised into five simple stages:

```text
01_audit   -> inspect PDFs and classify pages
02_extract -> extract text, layout, tables, and visual candidates
03_gold    -> select gold pages and evaluate against human annotations
04_objects -> build final document objects
05_report  -> produce cross-year analysis and the final extraction report
```

Run from the project root.

## Main Order

```bash
python scripts/01_data_preparation/00_pdf_extraction/01_audit/01_build_pdf_inventory.py
python scripts/01_data_preparation/00_pdf_extraction/01_audit/02_audit_pages.py
python scripts/01_data_preparation/00_pdf_extraction/01_audit/03_classify_pages.py
python scripts/01_data_preparation/00_pdf_extraction/01_audit/04_create_currency_unit_template.py

python scripts/01_data_preparation/00_pdf_extraction/02_extract/01_compare_text_extractors.py
python scripts/01_data_preparation/00_pdf_extraction/02_extract/02_extract_layout_blocks.py
python scripts/01_data_preparation/00_pdf_extraction/02_extract/03_detect_headers_footers.py
python scripts/01_data_preparation/00_pdf_extraction/02_extract/04_extract_table_candidates.py
python scripts/01_data_preparation/00_pdf_extraction/02_extract/05_detect_visual_candidates.py

python scripts/01_data_preparation/00_pdf_extraction/03_gold/01_select_gold_pages.py
python scripts/01_data_preparation/00_pdf_extraction/03_gold/02_generate_annotation_templates.py
python scripts/01_data_preparation/00_pdf_extraction/03_gold/03_select_double_annotation_subset.py
python scripts/01_data_preparation/00_pdf_extraction/03_gold/04_compute_annotation_reliability.py
python scripts/01_data_preparation/00_pdf_extraction/03_gold/05_evaluate_against_gold.py

python scripts/01_data_preparation/00_pdf_extraction/04_objects/01_build_document_objects.py
python scripts/01_data_preparation/00_pdf_extraction/04_objects/02_assign_quality_flags.py

python scripts/01_data_preparation/00_pdf_extraction/05_report/01_build_cross_year_analysis.py
python scripts/01_data_preparation/00_pdf_extraction/05_report/02_generate_pdf_extraction_report.py
```

The scripts use optional PDF libraries when available:

```text
PyMuPDF / fitz
pypdf
PyPDF2
pdfplumber
```

If a library is missing, the scripts skip that backend and record the limitation in the output.

## Output Layout

Outputs use the same stage labels as the scripts:

```text
results/01_data_preparation/00_pdf_extraction/01_audit/
  pdf_inventory.csv
  page_text_layer_audit.csv
  page_classification.csv

results/01_data_preparation/00_pdf_extraction/02_extract/
  text_extraction_comparison.csv
  text_extraction_summary.json
  layout_blocks.jsonl
  header_footer_candidates.jsonl
  table_extraction_comparison.csv
  multimodal_readiness.csv

results/01_data_preparation/00_pdf_extraction/03_gold/
  annotation_reliability.csv
  gold_evaluation_summary.csv

results/01_data_preparation/00_pdf_extraction/05_report/
  cross_year_extraction_quality.csv
  pdf_extraction_report.md

data/01_data_preparation/00_pdf_extraction/01_audit/
  currency_unit_audit.csv

data/gold_extraction/03_gold/
  gold_pages.csv
  gold_text.jsonl
  gold_layout.jsonl
  gold_tables.jsonl
  gold_visual_labels.csv
  double_annotation_pages.csv

data/01_data_preparation/00_pdf_extraction/04_objects/
  page_objects.jsonl
  block_objects.jsonl
  paragraph_objects.jsonl
  table_objects.jsonl
  figure_candidates.jsonl
```



