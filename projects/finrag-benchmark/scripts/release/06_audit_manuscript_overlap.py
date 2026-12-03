#!/usr/bin/env python3
"""Report exact sentence overlap between the FinRAG and GraphRAG manuscripts."""

from __future__ import annotations

import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
FINRAG = ROOT / "paper" / "longfinrag_acl" / "main.tex"
GRAPHRAG = ROOT.parent / "finrag-graphrag" / "paper" / "current" / "main.tex"
OUTPUT = ROOT / "release" / "manuscript_overlap_audit.json"


def sentences(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8")
    text = re.sub(r"%.*", "", text)
    text = re.sub(r"\\(?:citep|citet|ref|label)\{[^{}]*\}", "", text)
    text = re.sub(r"\\[A-Za-z*]+", "", text)
    text = re.sub(r"[{}$~]", " ", text)
    return [
        re.sub(r"\s+", " ", item).strip()
        for item in re.split(r"(?<=[.!?])\s+", text)
        if len(re.findall(r"[A-Za-z0-9']+", item)) >= 12
    ]


def main() -> None:
    finrag = sentences(FINRAG)
    graphrag = sentences(GRAPHRAG)
    shared = sorted(set(finrag) & set(graphrag), key=len, reverse=True)
    result = {
        "finrag_sentences": len(finrag),
        "graphrag_sentences": len(graphrag),
        "exact_shared_sentences": len(shared),
        "shared_sentences": shared,
        "interpretation": "Shared benchmark statistics are expected; exact prose should be rewritten unless unavoidable.",
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
