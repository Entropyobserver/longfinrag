# LongFinRAG

Code for PDF inspection, evidence preparation and diagnostic retrieval/QA experiments over annual reports.

This replaces the repository's earlier Oil RAG/DRA working tree. Git history is retained. The other four research projects are not included.

## Layout

- `projects/finrag-benchmark/scripts/`: active research scripts, including the revised file/page audits and the small financial-extraction prototype.
- `projects/finrag-benchmark/tests/`: synthetic regression tests; no model, PDF download or API call is needed.
- `projects/finrag-benchmark/code-notes/`: English-first, then Chinese walkthroughs of scripts 01 and 02.
- `projects/finrag-benchmark/release/source_manifest.csv`: original 15 reports, with official URLs and checksums.
- `paper/`: current manuscript source and its supporting-file status.
- `data/`: local-only location for downloaded PDFs and derived text; not bundled.

## Test the code

From the repository root, using Python 3.10 or later:

```bash
python -m pip install "pymupdf>=1.24.3"
python -m unittest discover -s projects/finrag-benchmark/tests -p "test_*.py" -v
```

The tests cover page-audit behavior and the narrow financial-extraction example. Passing tests do not establish correctness of all reports, labels or historical experiment results.

## Reconstruct local inputs

```bash
cd projects/finrag-benchmark
python scripts/release/02_download_and_verify_reports.py
python scripts/01_data_preparation/00_pdf_extraction/01_audit/01_build_pdf_inventory.py
python scripts/01_data_preparation/00_pdf_extraction/01_audit/02_audit_pages.py
```

The downloader contacts official source URLs and verifies files. PDFs remain on your machine. Scripts write local outputs under `data/` and `results/`. Do not run these commands against results you want to preserve without first choosing separate output paths where supported.

For retrieval/model experiments, install `projects/finrag-benchmark/requirements.txt` in a dedicated environment. Model downloads and hosted inference may require additional resources or costs. Hosted model availability is not guaranteed.

The information-extraction prototype reads two selected units from a locally reconstructed `rag_units.jsonl`. Its standard-library tests run without that corpus; the real-data example requires it. See its [instructions](projects/finrag-benchmark/scripts/01_data_preparation/02_information_extraction/README.md).

## Scope and limitations

This is a **research code snapshot with manuscript source**, not a new or corrected benchmark-data release. The 720-question data, extracted report text, model outputs, participant/audit records and experimental results are intentionally excluded. The current manuscript source is in [paper/](paper/); its appendix, bibliography, figures and compiled PDF have not yet been added. Several historical stages require local intermediate files and manual annotations; there is no claim of one-command reproduction from this snapshot.

File/page audits have focused regression tests. Most later research scripts have not yet been individually re-audited. Page-level text, image and table-candidate flags are heuristics, not human quality judgments. In particular, table detection can both miss tables and flag graphics.

Before loading other reports, use a separate source manifest and output inventory. The default manifest preserves the original 2010–2024 paper scope.

## Security and licensing

Never commit `.env`, tokens, source PDFs or derived publisher text. Use `.env.example` only as a blank template. The old repository tracked an environment file; removing it from the current tree does not erase historical commits. Rotate any credentials that were real and exposed. This update does not rewrite history.

Code uses the MIT license. The separate [data-license policy](projects/finrag-benchmark/release/DATA_LICENSE.md) excludes publisher-owned report text; no report redistribution permission is implied.

## 中文

本仓库包含 LongFinRAG 代码和 `paper/` 中的当前论文主文源码，不包含另外四个项目、原始年报、抽取原文、模型和私有审计记录。论文的附录、参考文献、图和编译后的 PDF 尚未加入。旧版 DRA 文件从最新版本移除，历史提交保留。

先运行测试，再按需下载并重建本地数据。第 01、02 步已有测试；后续脚本尚未全部逐个审计。本次没有发布“已修复的 720 题”，也不保证所有历史实验可以一键复现。代码讲解入口在 `projects/finrag-benchmark/code-notes/`。
