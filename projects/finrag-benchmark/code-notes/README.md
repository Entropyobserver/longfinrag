# Code workflow / 代码怎么走

先看脚本之间传什么文件，再点进单个脚本看函数怎么走。
First follow the files between scripts, then follow one record through the code.

## PDF audit / 年报审计阶段

```text
source_manifest.csv + annual-report PDFs
    |
    v
01_build_pdf_inventory.py  ->  pdf_inventory.csv  (one row per report)
                                   |
                    +--------------+-------------------+
                    v                                  v
           02_audit_pages.py               04_create_currency_unit_template.py
                    |                                  |
                    v                                  v
           page_text_layer_audit.csv        currency_unit_audit.csv
                    |                       (optional manual worksheet)
                    v
           03_classify_pages.py  ->  page_classification.csv
```

箭头表示**读取上一步的文件**，不是一个脚本自动运行另一个。04 是从 01 分出的可选工具，运行会覆盖工作表，不是 03 的下一步。
Arrows are data dependencies, not automatic calls. Script 04 is optional; rerunning it overwrites the worksheet.

**从这里读 / Start here:** [01：跟着一份 PDF 走完函数调用 / Trace one PDF](01-pdf-inventory.md)。
接着读：[02：逐页检查](02-page-audit.md)。
其他脚本可查[工作区索引 / workspace index](../../../docs/code-guide/README.md)。
