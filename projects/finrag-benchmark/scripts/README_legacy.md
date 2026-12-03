# Script Structure

Active scripts follow the same stage order as their outputs.

## Experiment Assumptions

Use the current benchmark candidate for all experiments:

```text
results/01_data_preparation/01_benchmark_generation/10_qa_audit_replacement/benchmark_candidate_720.jsonl
```

Main retrieval metrics are computed on the 660 answerable questions only. The 60 unanswerable questions should be evaluated separately for abstention or false-positive behavior, not mixed into Recall/MRR.

Methods with the suffix `-year` use oracle report-year routing from benchmark metadata. They are upper-bound routing settings, not fully end-to-end predicted-year systems.

Hybrid retrieval uses fixed reciprocal rank fusion with `k=60`; it is not tuned on the benchmark. The default reranker is `cross-encoder/ms-marco-MiniLM-L-6-v2`.

See `docs/04_experiment_design_bilingual.md` for the full reviewer-facing design.

| Stage | Script folder | Output folder | Purpose |
|---|---|---|---|
| 01 | `01_data_preparation/` | `results/01_data_preparation/` | PDF extraction and benchmark construction |
| 02 | `02_eval_corpus/` | `results/02_eval_corpus/` | Convert benchmark + RAG units into evaluation inputs |
| 03 | `03_chunking/` | `results/03_chunking/` | Compare object/page/window chunking |
| 04 | `04_bm25/` | `results/04_bm25/` | BM25 and BM25-year retrieval |
| 05 | `05_dense/` | `results/05_dense/` | Dense embedding retrieval |
| 06 | `06_hybrid/` | `results/06_hybrid/` | Hybrid BM25+dense retrieval |
| 07 | `07_reranker/` | `results/07_reranker/` | Cross-encoder reranking |
| 08 | `08_hierarchical_retrieval/` | `results/08_hierarchical_retrieval/` | Page-to-object hierarchical retrieval |
| 09 | `09_error_analysis/` | `results/09_error_analysis/` | Retrieval failure analysis |
| 10 | `10_significance/` | `results/10_significance/` | Main paired significance tests |
| 11 | `11_graph/` | `results/11_graph/` | Build graph nodes, edges, indexes, and diagnostics |
| 12 | `12_graph_rag/` | `results/12_graph_rag/` | Evaluate graph-expanded retrieval |
| 13 | `13_agentic_rag/` | `results/13_agentic_rag/` | Deterministic agentic planning, retrieval, and evidence verification |
| 14 | `14_graph_reranker/` | `results/14_graph_reranker/` | Rerank GraphRAG expanded candidate pools |
| 15 | `15_visual/` | `results/15_visual/` | Visual/chart-layout retrieval diagnostics |
| 16 | `16_end_to_end/` | `results/16_end_to_end/` | End-to-end RAG and safety-audit extensions |
| 17 | `17_edge_ablation/` | `results/17_edge_ablation/` | Graph edge-type ablation |
| 18 | `18_year_split_validation/` | `results/18_year_split_validation/` | Year-split graph validation |
| 19 | `19_significance_extensions/` | `results/19_significance_extensions/` | Significance tests for extension experiments |

## Run Commands

Basic BM25 experiment:

```powershell
python scripts\00_run_all.py
```

Add chunking:

```powershell
python scripts\00_run_all.py --with-chunking
```

Add dense and hybrid:

```powershell
python scripts\00_run_all.py --with-dense --with-hybrid
```

Run all main retrieval stages:

```powershell
python scripts\00_run_all.py --with-chunking --with-dense --with-hybrid --with-rerank --with-hierarchical --with-significance
```

Run retrieval plus GraphRAG and agentic retrieval:

```powershell
python scripts\00_run_all.py --with-chunking --with-dense --with-hybrid --with-rerank --with-hierarchical --with-significance --with-graph --with-graph-rag --with-graph-rerank --with-agentic --with-visual
```

Run only the new graph and agent stages after retrieval outputs already exist:

```powershell
python scripts\11_graph\01_build_graph.py
python scripts\11_graph\02_build_graph_indexes.py
python scripts\11_graph\03_graph_diagnostics.py
python scripts\12_graph_rag\01_evaluate_graph_expansion.py
python scripts\14_graph_reranker\01_rerank_graph_candidates.py
python scripts\13_agentic_rag\01_plan_questions.py
python scripts\13_agentic_rag\02_run_agentic_retrieval.py
python scripts\13_agentic_rag\03_verify_evidence.py
python scripts\15_visual\01_build_visual_inputs.py
python scripts\15_visual\02_evaluate_visual_retrieval.py
python scripts\15_visual\03_visual_layout_rerank.py
```

## Main Paper Result Files

```text
results/03_chunking/chunking_overall.csv
results/04_bm25/bm25_overall.csv
results/05_dense/dense_overall.csv
results/06_hybrid/hybrid_overall.csv
results/07_reranker/reranker_overall.csv
results/08_hierarchical_retrieval/hierarchical_overall.csv
results/09_error_analysis/bm25_failure_summary.csv
results/10_significance/significance_tests.csv
results/11_graph/graph_summary.json
results/11_graph/graph_diagnostics_by_type.csv
results/12_graph_rag/graph_expand_overall.csv
results/12_graph_rag/graph_expand_multihop.csv
results/14_graph_reranker/graph_rerank_overall.csv
results/14_graph_reranker/graph_rerank_multihop.csv
results/13_agentic_rag/agentic_retrieval_overall.csv
results/13_agentic_rag/agentic_verification_summary.csv
results/15_visual/visual_retrieval_overall.csv
results/15_visual/visual_layout_rerank_overall.csv
```

## New Graph and Agent Inputs/Outputs

```text
11_graph inputs:
  results/02_eval_corpus/eval_corpus.jsonl
  results/02_eval_corpus/eval_questions.jsonl
11_graph outputs:
  results/11_graph/graph_nodes.jsonl
  results/11_graph/graph_edges.jsonl
  results/11_graph/object_neighbors.json
  results/11_graph/entity_to_objects.json
  results/11_graph/metric_to_objects.json
  results/11_graph/graph_diagnostics_by_type.csv

12_graph_rag inputs:
  results/04_bm25/bm25_year_topk.jsonl
  results/06_hybrid/*_year_topk.jsonl
  results/11_graph/*.json
12_graph_rag outputs:
  results/12_graph_rag/*__graph_expand_topk.jsonl
  results/12_graph_rag/graph_expand_overall.csv
  results/12_graph_rag/graph_expand_by_type.csv
  results/12_graph_rag/graph_expand_multihop.csv

13_agentic_rag inputs:
  results/02_eval_corpus/eval_questions.jsonl
  results/12_graph_rag/*_topk.jsonl
13_agentic_rag outputs:
  results/13_agentic_rag/question_plans.jsonl
  results/13_agentic_rag/agentic_retrieval_topk.jsonl
  results/13_agentic_rag/agentic_retrieval_trace.jsonl
  results/13_agentic_rag/agentic_retrieval_overall.csv
  results/13_agentic_rag/agentic_verification_summary.csv

14_graph_reranker inputs:
  results/12_graph_rag/*__graph_expand_topk.jsonl
14_graph_reranker outputs:
  results/14_graph_reranker/*__graph_rerank_topk.jsonl
  results/14_graph_reranker/graph_rerank_overall.csv
  results/14_graph_reranker/graph_rerank_by_type.csv
  results/14_graph_reranker/graph_rerank_multihop.csv

15_visual inputs:
  results/02_eval_corpus/eval_questions.jsonl
  results/07_reranker/*_topk.jsonl
  results/14_graph_reranker/*_topk.jsonl
  results/13_agentic_rag/agentic_retrieval_topk.jsonl
15_visual outputs:
  results/15_visual/visual_page_inputs.jsonl
  results/15_visual/visual_retrieval_overall.csv
  results/15_visual/visual_retrieval_by_question.csv
  results/15_visual/visual_layout_rerank_topk.jsonl
  results/15_visual/visual_layout_rerank_overall.csv
```
