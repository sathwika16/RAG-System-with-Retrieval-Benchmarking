# Benchmark Report

## Experiment setup

- Dataset size: 8 curated FMCG supply-chain documents
- Queries: 10 labeled test queries
- Retrieval depth: top-k = 5
- Chunking tested: fixed and sentence_window
- Embeddings tested: tfidf and hashing_svd
- Retrieval modes tested: vector and hybrid
- Rerank tested: disabled and enabled

## Metrics captured

- Precision@5
- Recall@5
- Hit@5
- Retrieval latency in milliseconds
- Generation latency in milliseconds
- Total latency in milliseconds
- Estimated cost in USD per query

## Output files

- outputs/retrieval_summary.csv
- outputs/retrieval_details.csv
- outputs/latency_cost_summary.csv
- outputs/sample_answers.csv

## Key observations template

Use the generated CSV tables to fill these points before final submission:

1. Best quality configuration by recall and precision
2. Fastest configuration by total latency
3. Lowest cost configuration by estimated USD
4. Trade-off statement between quality and performance

## Hallucination and failure analysis template

- Cases where top retrieved document was irrelevant
- Cases where answer text included weakly grounded statements
- Cases where reranking improved or degraded top-1 relevance

## Improvements if more time

- Replace heuristic reranker with cross-encoder reranker
- Add true hybrid sparse retrieval with BM25 package and metadata filters
- Integrate live API cost logging from provider telemetry
- Add robustness queries with typos and ambiguous intent
