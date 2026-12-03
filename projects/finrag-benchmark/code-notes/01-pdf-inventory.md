# 01. Check the source PDFs

[Open the script](../scripts/01_data_preparation/00_pdf_extraction/01_audit/01_build_pdf_inventory.py)

## English

### Overall workflow

```text
INPUTS: source_manifest.csv + the PDF folder
                  |
                  v
1. Read the manifest (load_manifest)
   Read the ID, company, year, filename and expected checksum.
   Stop if required fields are missing or IDs/filenames repeat.
                  |
                  v
2. Check each listed PDF (inspect_report)
   Find the file -> compare its SHA-256 with the manifest.
   Open the PDF -> count pages -> sample text from up to 3 pages.
                  |
                  v
3. Collect results and errors (build_inventory)
   Continue checking the remaining reports if one fails.
                  |
                  v
4. Any report errors?
   YES -> Report errors. Keep the old CSV. Stop.
   NO  -> Write the CSV (write_csv). Print the totals.
                  |
                  v
OUTPUT: pdf_inventory.csv, one row per report
NEXT: Script 02 reads these file paths and checks every page.
```

### Follow one report

The manifest lists Equinor's 2010 report and its filename. The script locates that PDF, checks its fingerprint, then records its 308 pages. It keeps this result in memory and checks the next report. After all 15 reports pass, it writes 15 rows, covering 4,369 pages.

The manifest describes **what we intend to use**; the output records **what was checked**. The first-three-page text check only records an observation. It is not a pass/fail test and does not establish text or table quality throughout the PDF.

### Spoken explanation

This script checks that we are using the intended versions of the annual reports. It starts with a list of the reports for the experiment, called the source manifest. For each PDF, it compares the file's fingerprint with the one in the manifest. It then opens the PDF, counts the pages, and checks for readable text on the first few pages.

If a file is missing, has changed, or cannot be opened, the script reports the problem and keeps the previous inventory. Otherwise, it writes a CSV with one row per report. That way, we can trace each later experiment back to the exact files it used.

## 中文

### 整体流程

```text
输入：来源清单 source_manifest.csv + 存放 PDF 的文件夹
                  ↓
1. 读名单（load_manifest）
   读取编号、公司、年份、文件名和预期文件指纹。
   必填信息缺失，或编号、文件名重复，就停止。
                  ↓
2. 逐份检查文件（inspect_report）
   按文件名找到 PDF → 核对指纹，确认是指定版本。
   打开 PDF → 数页数 → 抽查最多前三页的文字。
                  ↓
3. 暂存结果和错误（build_inventory）
   一份失败了，也先记下问题，继续检查其他报告。
                  ↓
4. 有没有文件检查失败？
   有 → 报出问题，保留旧表，停止。
   无 → 写出新表（write_csv），显示报告数和总页数。
                  ↓
输出：pdf_inventory.csv，每份报告一行
下一步：第 02 个脚本读表中的文件路径，逐页检查。
```

### 跟着一份年报走

名单第一行写着 Equinor 的 2010 年报和文件名。程序找到这份 PDF，核对文件指纹，然后读到 308 页。它先把这一条结果放在内存里，再查下一份。15 份报告都通过后，才写出 15 行登记记录，合计 4,369 页。

来源清单写的是**打算用哪些文件**；输出登记表写的是**实际检查了哪些文件**。前三页的文字抽查只记录结果，不决定文件是否通过，也不能证明整份 PDF 的文字和表格都提取正确。

### 组会口语说明

这个脚本是为了确认：我们用的是实验指定的那一版年报。它先读一份来源清单，然后逐个核对 PDF 的文件指纹，看文件有没有被替换。核对通过后，它会打开 PDF，数一下页数，再抽查前三页，看能不能读到文字。

如果文件找不到、版本对不上，或者打不开，脚本就会报错，保留原来的登记表。都没问题，它才生成一张新的 CSV，每份年报占一行。这样以后回头看实验，我们就知道当时用的究竟是哪一版文件。
