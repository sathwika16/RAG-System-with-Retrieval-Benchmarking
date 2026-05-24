# Submission Checklist (Option B)

## 1) Code repository

Include these in your final zip/repo:

- src/rag_option_b/
- run_benchmark.py
- demo_cli.py
- requirements.txt
- data/docs/
- data/test_queries.json
- docs/architecture.md
- docs/benchmark_report.md

## 2) Mandatory output artifacts

Regenerate before submission:

```bash
python run_benchmark.py --top-k 5
```

Attach:

- outputs/dataset_stats.csv
- outputs/retrieval_details.csv
- outputs/retrieval_summary.csv
- outputs/latency_cost_summary.csv
- outputs/sample_answers.csv

## 3) Demo walkthrough (5-10 min)

Recommended flow:

1. Explain pipeline architecture from docs/architecture.md
2. Run benchmark command and show retrieval summary table
3. Open outputs/retrieval_summary.csv and compare vector vs hybrid, rerank on/off
4. Open outputs/latency_cost_summary.csv and explain latency/cost trade-offs
5. Run interactive demo command below and ask 2-3 queries live:

```bash
python demo_cli.py --chunking sentence_window --embedding tfidf --mode hybrid --rerank --top-k 5
```

## 4) Brief talking points

- Why hybrid retrieval: combines lexical BM25 signal with semantic vector signal
- Why rerank: improves relevance concentration in top-k
- Quality metric focus: precision@5, recall@5, hit@5
- Practical constraints: higher quality usually increases latency
- Hallucination control: extractive answers with source chunk IDs

## 5) Optional polish

- Add a short slide with best quality config vs fastest config
- Add one failure case and how reranking changed the result
- Add next-step roadmap: neural reranker, production API cost instrumentation
