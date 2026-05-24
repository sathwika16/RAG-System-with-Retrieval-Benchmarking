from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

from .chunking import chunk_documents
from .embeddings import build_embedder
from .generator import generate_grounded_answer
from .ingest import iter_document_stats, load_documents
from .retrieval import HybridRetriever


INPUT_TOKEN_COST_PER_1K = 0.00015
OUTPUT_TOKEN_COST_PER_1K = 0.00060


@dataclass
class QuerySpec:
    query_id: str
    query: str
    expected_answer: str
    relevant_doc_ids: list[str]


def _precision_at_k(retrieved_doc_ids: list[str], relevant: set[str], k: int) -> float:
    if k == 0:
        return 0.0
    hits = sum(1 for doc_id in retrieved_doc_ids[:k] if doc_id in relevant)
    return hits / k


def _recall_at_k(retrieved_doc_ids: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    hits = len(set(retrieved_doc_ids[:k]).intersection(relevant))
    return hits / len(relevant)


def load_queries(query_file: Path) -> list[QuerySpec]:
    raw = json.loads(query_file.read_text(encoding="utf-8"))
    return [QuerySpec(**item) for item in raw]


def _estimate_tokens(text: str) -> int:
    # Rough estimate used for relative cost comparison.
    return max(1, int(len(text) / 4))


def _estimate_cost_usd(query: str, answer: str, retrieved_context: str) -> float:
    input_tokens = _estimate_tokens(query) + _estimate_tokens(retrieved_context)
    output_tokens = _estimate_tokens(answer)
    return (input_tokens / 1000.0) * INPUT_TOKEN_COST_PER_1K + (output_tokens / 1000.0) * OUTPUT_TOKEN_COST_PER_1K


def run_benchmark(
    data_dir: Path,
    query_file: Path,
    output_dir: Path,
    top_k: int = 5,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)

    documents = load_documents(data_dir)
    queries = load_queries(query_file)

    pd.DataFrame(iter_document_stats(documents)).to_csv(output_dir / "dataset_stats.csv", index=False)

    chunking_strategies = ["fixed", "sentence_window"]
    embedding_models = ["tfidf", "hashing_svd"]
    retrieval_modes = ["vector", "hybrid"]
    rerank_options = [False, True]

    detail_rows: list[dict] = []
    summary_rows: list[dict] = []
    sample_answers: list[dict] = []

    for chunking in chunking_strategies:
        chunks = chunk_documents(documents, strategy=chunking)

        for embedding_name in embedding_models:
            retriever = HybridRetriever(chunks=chunks, embedder=build_embedder(embedding_name))
            for retrieval_mode in retrieval_modes:
                for rerank_enabled in rerank_options:
                    p_scores: list[float] = []
                    r_scores: list[float] = []
                    h_scores: list[float] = []
                    retrieval_latencies_ms: list[float] = []
                    generation_latencies_ms: list[float] = []
                    total_costs: list[float] = []

                    for q in queries:
                        t0 = time.perf_counter()
                        retrieved = retriever.search(
                            q.query,
                            top_k=top_k,
                            mode=retrieval_mode,
                            rerank=rerank_enabled,
                        )
                        retrieval_latency_ms = (time.perf_counter() - t0) * 1000.0

                        t1 = time.perf_counter()
                        answer = generate_grounded_answer(q.query, retrieved)
                        generation_latency_ms = (time.perf_counter() - t1) * 1000.0

                        retrieved_doc_ids = [r.doc_id for r in retrieved]
                        relevant = set(q.relevant_doc_ids)
                        context_joined = "\n".join(r.text for r in retrieved)
                        est_cost = _estimate_cost_usd(q.query, answer, context_joined)

                        p_at_k = _precision_at_k(retrieved_doc_ids, relevant, top_k)
                        r_at_k = _recall_at_k(retrieved_doc_ids, relevant, top_k)
                        hit_at_k = 1.0 if set(retrieved_doc_ids).intersection(relevant) else 0.0

                        p_scores.append(p_at_k)
                        r_scores.append(r_at_k)
                        h_scores.append(hit_at_k)
                        retrieval_latencies_ms.append(retrieval_latency_ms)
                        generation_latencies_ms.append(generation_latency_ms)
                        total_costs.append(est_cost)

                        detail_rows.append(
                            {
                                "query_id": q.query_id,
                                "query": q.query,
                                "chunking": chunking,
                                "embedding": embedding_name,
                                "retrieval_mode": retrieval_mode,
                                "rerank": rerank_enabled,
                                "precision_at_k": p_at_k,
                                "recall_at_k": r_at_k,
                                "hit_at_k": hit_at_k,
                                "retrieval_latency_ms": retrieval_latency_ms,
                                "generation_latency_ms": generation_latency_ms,
                                "estimated_cost_usd": est_cost,
                                "retrieved_doc_ids": "|".join(retrieved_doc_ids),
                                "expected_doc_ids": "|".join(q.relevant_doc_ids),
                            }
                        )

                    for q in queries[:3]:
                        retrieved = retriever.search(
                            q.query,
                            top_k=top_k,
                            mode=retrieval_mode,
                            rerank=rerank_enabled,
                        )
                        answer = generate_grounded_answer(q.query, retrieved)
                        sample_answers.append(
                            {
                                "query_id": q.query_id,
                                "chunking": chunking,
                                "embedding": embedding_name,
                                "retrieval_mode": retrieval_mode,
                                "rerank": rerank_enabled,
                                "query": q.query,
                                "answer": answer,
                            }
                        )

                    summary_rows.append(
                        {
                            "chunking": chunking,
                            "embedding": embedding_name,
                            "retrieval_mode": retrieval_mode,
                            "rerank": rerank_enabled,
                            "num_docs": len(documents),
                            "num_chunks": len(chunks),
                            "mean_precision_at_k": sum(p_scores) / len(p_scores),
                            "mean_recall_at_k": sum(r_scores) / len(r_scores),
                            "mean_hit_at_k": sum(h_scores) / len(h_scores),
                            "mean_retrieval_latency_ms": sum(retrieval_latencies_ms) / len(retrieval_latencies_ms),
                            "mean_generation_latency_ms": sum(generation_latencies_ms) / len(generation_latencies_ms),
                            "mean_total_latency_ms": (sum(retrieval_latencies_ms) + sum(generation_latencies_ms))
                            / len(retrieval_latencies_ms),
                            "mean_estimated_cost_usd": sum(total_costs) / len(total_costs),
                        }
                    )

    details_df = pd.DataFrame(detail_rows).sort_values(
        ["chunking", "embedding", "retrieval_mode", "rerank", "query_id"]
    )
    summary_df = pd.DataFrame(summary_rows).sort_values(
        ["mean_hit_at_k", "mean_recall_at_k", "mean_precision_at_k", "mean_total_latency_ms"],
        ascending=[False, False, False, True],
    )
    answers_df = pd.DataFrame(sample_answers)

    latency_cost_df = summary_df[
        [
            "chunking",
            "embedding",
            "retrieval_mode",
            "rerank",
            "mean_retrieval_latency_ms",
            "mean_generation_latency_ms",
            "mean_total_latency_ms",
            "mean_estimated_cost_usd",
        ]
    ].sort_values("mean_total_latency_ms", ascending=True)

    details_df.to_csv(output_dir / "retrieval_details.csv", index=False)
    summary_df.to_csv(output_dir / "retrieval_summary.csv", index=False)
    answers_df.to_csv(output_dir / "sample_answers.csv", index=False)
    latency_cost_df.to_csv(output_dir / "latency_cost_summary.csv", index=False)

    best = summary_df.iloc[0].to_dict() if not summary_df.empty else {}

    return {
        "best_config": best,
        "summary": [asdict(QuerySpec(**{**q.__dict__})) for q in queries],
        "artifacts": {
            "dataset_stats": str(output_dir / "dataset_stats.csv"),
            "retrieval_details": str(output_dir / "retrieval_details.csv"),
            "retrieval_summary": str(output_dir / "retrieval_summary.csv"),
            "sample_answers": str(output_dir / "sample_answers.csv"),
            "latency_cost_summary": str(output_dir / "latency_cost_summary.csv"),
        },
    }
