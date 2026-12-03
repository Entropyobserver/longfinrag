from __future__ import annotations

import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
IS_PUBLIC_SNAPSHOT = (ROOT / "data/longfinrag_v1.0.jsonl").is_file()
PAPER = ROOT / "paper" if IS_PUBLIC_SNAPSHOT else ROOT / "paper" / "longfinrag_acl"
RELEASE = ROOT if IS_PUBLIC_SNAPSHOT else ROOT / "release" / "github-snapshot"


def latex_checks() -> dict[str, object]:
    source = (PAPER / "main.tex").read_text(encoding="utf-8")
    bibliography = (PAPER / "references.bib").read_text(encoding="utf-8")

    citations = {
        key.strip()
        for group in re.findall(r"\\cite\w*\{([^}]+)\}", source)
        for key in group.split(",")
    }
    bib_keys = set(re.findall(r"@\w+\{([^,]+),", bibliography))
    labels = re.findall(r"\\label\{([^}]+)\}", source)
    references = re.findall(r"\\(?:ref|pageref|autoref)\{([^}]+)\}", source)
    floats = re.findall(r"\\begin\{(table\*?|figure\*?)\}(\[[^]]+\])?", source)

    return {
        "citations": len(citations),
        "missing_citations": sorted(citations - bib_keys),
        "labels": len(labels),
        "duplicate_labels": sorted({label for label in labels if labels.count(label) > 1}),
        "missing_references": sorted(set(references) - set(labels)),
        "floats": len(floats),
        "floats_without_ht": [kind for kind, placement in floats if "h" not in (placement or "")],
    }


def release_checks() -> dict[str, object]:
    required = [
        "LICENSE",
        "DATA_LICENSE.md",
        "README.md",
        "CHANGELOG.md",
        "VERSION",
        "requirements.txt",
        "manifests/source_manifest.csv",
        "schema/benchmark.schema.json",
        "data/longfinrag_v1.0.jsonl",
        "scripts/release/03_validate_release.py",
        "scripts/release/05_build_public_e2e_outputs.py",
        "scripts/release/08_audit_scripts.py",
        "results/end_to_end/generations.jsonl",
        "results/end_to_end/judgments.jsonl",
        "results/end_to_end/README.md",
        "paper/main.tex",
        "paper/references.bib",
    ]
    files = {
        path: {
            "exists": (RELEASE / path).is_file(),
            "bytes": (RELEASE / path).stat().st_size if (RELEASE / path).is_file() else 0,
        }
        for path in required
    }

    known_identity_terms = ("Entropy" + "observer", "Xiao" + "jing")
    sensitive_patterns = {
        "personal_name": re.compile("|".join(known_identity_terms), re.IGNORECASE),
        "local_user_path": re.compile(r"Users[\\/]J", re.IGNORECASE),
        "email": re.compile(r"[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}", re.IGNORECASE),
        "literal_api_secret": re.compile(
            r"(?:api[_ -]?key|token)\s*[:=]\s*['\"](?!\$\{|<|your[_ -])[A-Za-z0-9_-]{16,}",
            re.IGNORECASE,
        ),
    }
    findings: list[dict[str, object]] = []
    excluded_suffixes = {".pdf", ".pyc", ".png", ".jpg", ".jpeg"}
    for path in RELEASE.rglob("*"):
        if not path.is_file() or ".git" in path.parts or path.suffix.lower() in excluded_suffixes:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for name, pattern in sensitive_patterns.items():
            for match in pattern.finditer(text):
                findings.append(
                    {
                        "type": name,
                        "file": str(path.relative_to(RELEASE)),
                        "line": text.count("\n", 0, match.start()) + 1,
                        "match": match.group(0),
                    }
                )

    paper_matches_release = (
        (PAPER / "main.tex").read_bytes() == (RELEASE / "paper" / "main.tex").read_bytes()
        and (PAPER / "references.bib").read_bytes()
        == (RELEASE / "paper" / "references.bib").read_bytes()
    )

    return {
        "required_files": files,
        "missing_files": [path for path, info in files.items() if not info["exists"]],
        "sensitive_findings": findings,
        "paper_matches_release": paper_matches_release,
    }


def main() -> None:
    report = {
        "latex": latex_checks(),
        "release": release_checks(),
    }
    output = (
        ROOT / "results" / "aggregate" / "submission_audit.json"
        if IS_PUBLIC_SNAPSHOT
        else ROOT / "release" / "submission_audit.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"output: {output}")


if __name__ == "__main__":
    main()
