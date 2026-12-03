#!/usr/bin/env python3
"""Run the LongFinRAG system experiments.

Default run:
  01 build normalized corpus/questions
  03 run BM25 retrieval
  07 run BM25 failure analysis

Optional flags add chunking, dense retrieval, hybrid retrieval, hierarchical
retrieval, reranking, and significance tests. GraphRAG, agentic, embedding,
and multimodal experiments have their own project directories.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_BENCHMARK = (
    PROJECT_ROOT
    / "results"
    / "01_data_preparation"
    / "01_benchmark_generation"
    / "10_qa_audit_replacement"
    / "benchmark_candidate_720.jsonl"
)


def run_step(args: list[str]) -> None:
    print("\n==>", " ".join(str(part) for part in args), flush=True)
    subprocess.run(args, cwd=PROJECT_ROOT, check=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--benchmark-file",
        type=Path,
        default=DEFAULT_BENCHMARK,
        help="Benchmark JSONL to evaluate. Defaults to the current 720-item benchmark candidate.",
    )
    parser.add_argument(
        "--with-chunking",
        action="store_true",
        help="Also compare object/page/window chunk granularities with BM25-year retrieval.",
    )
    parser.add_argument("--with-dense", action="store_true", help="Run dense embedding retrieval.")
    parser.add_argument(
        "--dense-models",
        nargs="+",
        default=["intfloat/e5-large-v2", "BAAI/bge-m3", "Qwen/Qwen3-Embedding-0.6B"],
        help="Dense embedding models to evaluate when --with-dense is set.",
    )
    parser.add_argument("--with-hybrid", action="store_true", help="Fuse BM25 with dense retrieval using RRF in both settings.")
    parser.add_argument("--with-hierarchical", action="store_true", help="Run page-to-object hierarchical retrieval.")
    parser.add_argument("--with-rerank", action="store_true", help="Rerank available top-k retrieval files.")
    parser.add_argument("--with-significance", action="store_true", help="Run paired significance tests for main retrieval comparisons.")
    parser.add_argument(
        "--reranker-model",
        default="cross-encoder/ms-marco-MiniLM-L-6-v2",
        help="Cross-encoder reranker model for --with-rerank.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.benchmark_file.exists():
        raise FileNotFoundError(args.benchmark_file)

    python = sys.executable

    run_step(
        [
            python,
            str(SCRIPT_DIR / "02_eval_corpus" / "01_build_eval_corpus.py"),
            "--benchmark-file",
            str(args.benchmark_file),
        ]
    )
    if args.with_chunking:
        run_step([python, str(SCRIPT_DIR / "03_chunking" / "01_evaluate_chunking.py")])

    run_step([python, str(SCRIPT_DIR / "04_bm25" / "01_evaluate_bm25.py")])

    if args.with_dense:
        run_step(
            [
                python,
                str(SCRIPT_DIR / "05_dense" / "01_evaluate_dense.py"),
                "--models",
                *args.dense_models,
            ]
        )
        run_step([python, str(SCRIPT_DIR / "05_dense" / "02_collect_dense_results.py")])
        run_step(
            [
                python,
                str(SCRIPT_DIR / "05_dense" / "01_evaluate_dense.py"),
                "--year-filter",
                "--models",
                *args.dense_models,
            ]
        )

    if args.with_hybrid:
        run_step([python, str(SCRIPT_DIR / "06_hybrid" / "01_evaluate_hybrid.py"), "--setting", "unrestricted"])
        run_step([python, str(SCRIPT_DIR / "06_hybrid" / "01_evaluate_hybrid.py"), "--setting", "year"])

    if args.with_hierarchical:
        if not args.with_chunking:
            run_step([python, str(SCRIPT_DIR / "03_chunking" / "01_evaluate_chunking.py")])
        run_step(
            [
                python,
                str(SCRIPT_DIR / "08_hierarchical_retrieval" / "01_evaluate_hierarchical_retrieval.py"),
                "--setting",
                "unrestricted",
            ]
        )
        run_step(
            [
                python,
                str(SCRIPT_DIR / "08_hierarchical_retrieval" / "01_evaluate_hierarchical_retrieval.py"),
                "--setting",
                "year",
            ]
        )

    if args.with_rerank:
        run_step(
            [
                python,
                str(SCRIPT_DIR / "07_reranker" / "01_evaluate_reranker.py"),
                "--reranker-model",
                args.reranker_model,
            ]
        )

    run_step([python, str(SCRIPT_DIR / "09_error_analysis" / "01_error_analysis.py")])
    run_step([python, str(SCRIPT_DIR / "09_error_analysis" / "02_cross_model_error_analysis.py")])
    run_step([python, str(SCRIPT_DIR / "09_error_analysis" / "03_select_qualitative_cases.py")])

    if args.with_significance:
        run_step([python, str(SCRIPT_DIR / "10_significance" / "01_significance_tests.py")])

    print(
        "\nDone. Main result files:\n"
        "  results/02_eval_corpus/eval_corpus_summary.json\n"
        "  results/03_chunking/chunking_overall.csv\n"
        "  results/04_bm25/bm25_overall.csv\n"
        "  results/05_dense/dense_overall.csv\n"
        "  results/06_hybrid/hybrid_overall.csv\n"
        "  results/07_reranker/reranker_overall.csv\n"
        "  results/08_hierarchical_retrieval/hierarchical_overall.csv\n"
        "  results/09_error_analysis/bm25_failure_summary.csv\n"
        "  results/10_significance/significance_tests.csv\n"
    )


if __name__ == "__main__":
    main()
