# Local source data

The repository does not bundle source PDFs or extracted report text.

Run `projects/finrag-benchmark/scripts/release/02_download_and_verify_reports.py` to fetch the 15 English reports from official URLs and verify their checksums. The downloader creates `data/reports/en/` locally.

Later scripts write derived units under `data/01_data_preparation/`. Do not publish these text-bearing intermediates as if the code license covered them.
