# Financial fact extraction

## English

This is a small rule-based example. It reads two existing, manually checked text units and writes five financial facts. It does not modify the PDF extraction, benchmark, retrieval or QA pipeline. It makes no API calls and needs only Python's standard library.

```text
rag_units.jsonl + examples.json + source_manifest.csv
    -> select two passages by unit ID
    -> match the supported income/EPS and cash-flow sentences
    -> extract metric, period, value, currency and scale
    -> attach company, source text, page and unit ID
    -> financial_facts.jsonl
```

From the benchmark project directory:

```powershell
python scripts/01_data_preparation/02_information_extraction/01_extract_financial_facts.py
```

Expected output: two passages produce five facts. On page 58 of the 2024 report: net income 8,829 million USD and EPS 3.12 USD/share for 2024; net income 11,904 million USD and EPS 3.93 USD/share for 2023. On page 7: cash flow from operations after taxes paid is 17.9 billion USD for 2024.

Company comes from the manifest. Financial periods come from the sentence, not the report year. Values are decimal strings, keeping scale separate: `"8829"` with `"million"`, not 8,829 dollars.

Rules deliberately support only these sentence patterns and USD. They do not understand arbitrary wording, tables, adjusted EPS, other currencies or causes. Unmatched selected passages fail visibly. The output contains publisher text and is internal working data, not a public release. The older source corpus is reused; this does not repair or validate the entire corpus.

## 中文

这是一个小型规则示例，不是通用财报理解模型。它只读两段已经人工核对过的原文，生成五条财务事实。不改原有处理和实验流程，不调用 API，只用 Python 标准库。

流程：读现有文字单元和例子编号 → 选中两段原文 → 按明确句式识别指标、年份、数值和单位 → 附上公司和原文位置 → 单独写结果。

在 benchmark 项目目录运行上面的命令，结果位于：
`results/01_data_preparation/02_information_extraction/financial_facts.jsonl`。

公司从来源清单读取。数字所属年份从句子读取：2024 年报里的 2023 年净利润仍记为 2023。数值用字符串保存，单位另存，例如 `"8829"` 加 `"million"`，不把百万和十亿混在一起。

这个版本只支持这两个例子的美元句式，不支持任意改写、表格或原因分析。遇到不支持的选定原文会报错，不悄悄猜答案。结果保留原文，只供内部验证，不直接打包进公开数据。
