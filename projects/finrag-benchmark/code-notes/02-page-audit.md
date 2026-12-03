# 02. Check every page

[Open the script](../scripts/01_data_preparation/00_pdf_extraction/01_audit/02_audit_pages.py)

## English

### Overall workflow

Script 01 records one row per report. Script 02 opens those reports and records one row per page.

```text
INPUT: pdf_inventory.csv from script 01
                  |
                  v
1. Read the inventory (load_inventory)
   Check that each report has a path, checksum and page count.
                  |
                  v
2. Open one report (audit_report)
   Verify its checksum and check its page count.
                  |
                  v
3. Measure each page (inspect_page)
   Extract text -> count characters and numbers.
   Count embedded images and estimate their page coverage.
   Detect possible tables and record their count and positions.
   Record a text excerpt and a text-status flag.
                  |
                  v
4. Repeat for the remaining reports (main)
   Any report or page errors?
   YES -> Report the errors; keep the old output.
   NO  -> Write the page records (write_csv).
                  |
                  v
OUTPUT: page_text_layer_audit.csv
NEXT: Script 03 uses these measurements to classify pages.
```

### Follow one page

The inventory says the 2010 report has 308 pages. The script verifies that PDF, then starts with page 1. It extracts the page's text, measures its text and embedded images, and stores the result with the document ID, page number and checksum. It repeats this for all 308 pages, then moves to the next report.

For example, text containing `Revenue 120.5 98.3 87.1` produces a numeric count of 3. This is a count of number-like strings, not a check that those values are correct.

The full paper corpus produces 4,369 page rows. This step does not run OCR, verify tables, or judge answer evidence. Image coverage only measures embedded images, not all vector charts. Text-status and OCR flags are rough screening rules; a sparse cover page does not necessarily need OCR.

### Spoken explanation

The first script checks which PDF files we are using. This script looks inside them, one page at a time. Before opening a report, it checks that the file still matches the inventory. It also checks the page count.

For each page, it records text, numbers and embedded images. It also checks for possible tables and records where they are. If any page fails, it reports the problem and keeps the previous output. Otherwise, it writes one row per page. These are automatic checks, not a manual judgment that the content is correct.

The table fields are `table_candidate_count`, `table_candidate_bboxes` and `table_detection_method`. Boxes are [left, top, right, bottom] in unrotated PDF-page coordinates, using a top-left origin. A zero count means no candidate was found, not that no table exists. This line-based detector does not establish table completeness or cell accuracy. Script 03 preserves the fields but its classification rules have not been changed to depend on them.

**Before running:** The inventory needs a `sha256` column. If it is missing, generate an inventory with the updated script 01. Use separate input and output paths when testing, so the paper's results stay unchanged.

## 中文

### 整体流程

第 01 步每份报告记一行。第 02 步打开这些报告，每一页记一行。

```text
输入：第 01 步生成的 pdf_inventory.csv
                  ↓
1. 读登记表（load_inventory）
   检查每份报告是否有路径、文件指纹和页数。
                  ↓
2. 打开一份报告（audit_report）
   核对文件指纹，再核对页数。
                  ↓
3. 逐页统计（inspect_page）
   读取文字 → 统计字符数、数字个数。
   统计内嵌图片数量，估算图片占页面多少面积。
   检测疑似表格，记录数量和位置。
   保留一段文字摘录，再按文字量打一个初步标签。
                  ↓
4. 继续检查剩余报告（main）
   有没有报告或页面检查失败？
   有 → 报出问题，保留旧结果。
   无 → 写出逐页记录（write_csv）。
                  ↓
输出：page_text_layer_audit.csv
下一步：第 03 个脚本用这些数值给页面分类。
```

### 跟着一页走

登记表写着：2010 年年报有 308 页。程序核对文件后，从第一页开始读。它把这一页的文字量、数字计数和图片信息记下来，同时附上报告编号、页码和文件指纹。308 页查完，再打开下一份报告。

例如，读到 `Revenue 120.5 98.3 87.1`，就记为三个数字。这只是在数数字形式的字符串，不是在核查收入数字对不对。

论文的全部报告对应 4,369 条页面记录。这一步不做 OCR，不核对表格，也不判断文字能否支持答案。图片面积只统计内嵌图片，不包括所有矢量图表。文字少和 OCR 提示都只是粗略规则；封面字少，不代表它需要 OCR。

### 组会口语说明

第一个脚本核对我们用了哪些 PDF，这个脚本打开它们，一页一页地检查。打开一份报告前，它先确认文件还是登记表记录的那一版，再核对页数。

每一页，它会记录文字、数字和内嵌图片，还会检查有没有疑似表格，把数量和位置记下来。有页面检查失败，就报出问题，保留原来的结果；全部成功，才写出每页一行的表。这些是自动检查，不代表人工确认过内容正确。

新增三列：`table_candidate_count` 是候选数量，`table_candidate_bboxes` 是位置，`table_detection_method` 是方法。坐标依次是左、上、右、下，以未旋转页面左上角为原点。数量为零只表示没找到候选，不能断定没有表格；找到了也不代表表格完整或单元格正确。第 03 步会保留这些列，尚未修改它的分类规则来使用这些列。

**运行前注意：** 输入登记表必须有 `sha256` 列。没有的话，先用新版第 01 个脚本生成登记表。测试时单独指定输入和输出位置，不覆盖论文结果。
