# 05_indexing

Build the curated RAG-ready corpus from the full document object store.

Input:

```text
data/01_data_preparation/00_pdf_extraction/04_objects/all_document_objects.jsonl
```

Output:

```text
data/01_data_preparation/00_pdf_extraction/05_indexing/rag_units.jsonl
results/01_data_preparation/00_pdf_extraction/05_indexing/rag_unit_summary.json
```

Run:

```powershell
python .\01_build_rag_units.py
```

This stage keeps `paragraph`, `heading`, and `table` objects, removes duplicated
`table_candidate` objects, and filters table-of-contents, cover-page noise,
very short text, and weak tables.
