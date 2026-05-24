# Option B Architecture

## High-level pipeline

1. Ingestion Layer
- Loads `.md`, `.txt`, and `.pdf` files.
- Normalizes them into `Document` objects with `doc_id`, `title`, and `text`.

2. Chunking Layer
- Strategy A: `fixed` chunks with overlap.
- Strategy B: `sentence_window` chunks to preserve sentence boundaries.
- Produces `Chunk` objects with traceable IDs.

3. Embedding Layer
- Embedding A: TF-IDF bi-gram vectorizer.
- Embedding B: Hashing vectorizer + SVD projection.
- Converts chunk text and query text into a shared vector space.

4. Retrieval Layer
- Computes cosine similarity between query vector and chunk vectors.
- Computes BM25 lexical scores over chunks.
- Supports two retrieval modes:
	- `vector`: cosine-only retrieval
	- `hybrid`: weighted fusion of normalized vector and BM25 scores
- Returns top-k scored chunks.

5. Reranking Layer
- Optional second-pass reranker over candidate pool.
- Uses lexical query-chunk overlap density to adjust ranking.

6. Grounded Answer Layer
- Selects high-overlap sentences from retrieved chunks.
- Builds extractive answer with source chunk citations.

7. Evaluation Layer
- Uses 10 labeled queries with expected answers and relevant documents.
- Computes precision@k, recall@k, and hit@k.
- Measures retrieval and generation latency per query.
- Estimates per-query cost based on token approximations.
- Produces per-query and summary CSV reports.

## Data flow

- Raw documents -> normalized documents -> chunked text -> embeddings -> vector index
- User query -> query embedding -> top-k chunks -> grounded answer + citations
- Query set -> repeated retrieval runs across configurations -> benchmark tables

## Component responsibilities

- `ingest.py`: source loading + document stats
- `chunking.py`: chunk strategy logic
- `embeddings.py`: embedding models and factory
- `retrieval.py`: vector index and top-k search
- `retrieval.py`: vector index, BM25 index, hybrid retriever, reranker
- `generator.py`: extractive grounded answer synthesis
- `benchmark.py`: evaluation loop and artifact generation
- `run_benchmark.py`: benchmark CLI entrypoint
- `demo_cli.py`: interactive demo walkthrough tool

## State and memory design

- Stateless runtime for simplicity.
- Index state is in-memory per run.
- Benchmark outputs persisted as CSV artifacts in `outputs/`.

## Trade-offs

- TF-IDF is interpretable and lightweight, but not semantic like deep embeddings.
- Hashing+SVD reduces dimensionality, but can lose fine lexical signals.
- Hybrid retrieval improves lexical coverage but adds scoring complexity.
- Reranking improves relevance concentration but adds latency.
- Extractive answer generation avoids hallucination risk, but reduces fluency.
