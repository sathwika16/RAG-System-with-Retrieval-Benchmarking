# Option B: RAG System with Retrieval Benchmarking

This repository is a complete baseline for **GCPL AI Intern Hackathon - Option B**.

## What is implemented

- Document ingestion (`.md`, `.txt`, `.pdf`)
- Two chunking strategies:
  - `fixed` (character chunks with overlap)
  - `sentence_window` (sentence windows with stride)
- Two embedding models:
  - `tfidf`
  - `hashing_svd`
- Retrieval modes:
  - `vector` (cosine similarity)
  - `hybrid` (BM25 + vector weighted fusion)
- Optional reranking stage (lexical overlap reranker)
- Grounded answer generation (extractive with source chunk IDs)
- Mandatory benchmark with 10 labeled test queries
- Evaluation metrics: precision@k, recall@k, hit@k
- Latency and cost analysis per configuration

## Project Structure

- `data/docs/`: curated dataset documents
- `data/test_queries.json`: evaluation queries with expected answers and relevant docs
- `src/rag_option_b/`: ingestion, chunking, embedding, retrieval, generation, benchmark modules
- `run_benchmark.py`: CLI entrypoint
- `demo_cli.py`: interactive demo with retrieval mode and rerank switches
- `outputs/`: generated benchmark artifacts

## Setup

```bash
pip install -r requirements.txt
```

## Run

```bash
python run_benchmark.py --top-k 5

# interactive demo (hybrid + rerank)
python demo_cli.py --chunking sentence_window --embedding tfidf --mode hybrid --rerank --top-k 5
```

## Output Artifacts

- `outputs/dataset_stats.csv`
- `outputs/retrieval_details.csv`
- `outputs/retrieval_summary.csv`
- `outputs/sample_answers.csv`
- `outputs/latency_cost_summary.csv`

## Why this satisfies the brief

- Includes ingestion, chunking, embeddings, vector and hybrid retrieval, reranked grounded answers
- Includes comparative testing (2 chunking strategies and 2 embedding models)
- Includes at least 10 test queries with expected answers
- Produces retrieval quality comparisons plus latency and cost estimates

## Next steps

- Add optional neural reranker for stronger ranking quality
- Add true LLM API cost instrumentation for live model pricing
- Expand benchmark with adversarial and noisy queries
