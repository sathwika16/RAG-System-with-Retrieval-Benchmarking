from __future__ import annotations

import argparse
from pathlib import Path

from rich import print
from rich.table import Table

from src.rag_option_b.benchmark import run_benchmark


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Option B RAG benchmark")
    parser.add_argument("--data-dir", default="data/docs", help="Directory containing source documents")
    parser.add_argument("--queries", default="data/test_queries.json", help="JSON file with test queries")
    parser.add_argument("--output-dir", default="outputs", help="Directory to store benchmark outputs")
    parser.add_argument("--top-k", type=int, default=5, help="Top-k retrieved chunks")
    args = parser.parse_args()

    result = run_benchmark(
        data_dir=Path(args.data_dir),
        query_file=Path(args.queries),
        output_dir=Path(args.output_dir),
        top_k=args.top_k,
    )

    print("[bold green]Benchmark complete.[/bold green]")
    print("Best configuration:")

    table = Table(show_header=True, header_style="bold magenta")
    for col in [
        "chunking",
        "embedding",
        "retrieval_mode",
        "rerank",
        "num_docs",
        "num_chunks",
        "mean_precision_at_k",
        "mean_recall_at_k",
        "mean_hit_at_k",
        "mean_total_latency_ms",
        "mean_estimated_cost_usd",
    ]:
        table.add_column(col)

    best = result.get("best_config", {})
    if best:
        table.add_row(
            str(best.get("chunking", "")),
            str(best.get("embedding", "")),
            str(best.get("retrieval_mode", "")),
            str(best.get("rerank", "")),
            str(best.get("num_docs", "")),
            str(best.get("num_chunks", "")),
            f"{best.get('mean_precision_at_k', 0):.3f}",
            f"{best.get('mean_recall_at_k', 0):.3f}",
            f"{best.get('mean_hit_at_k', 0):.3f}",
            f"{best.get('mean_total_latency_ms', 0):.2f}",
            f"{best.get('mean_estimated_cost_usd', 0):.6f}",
        )
    print(table)

    print("Artifacts:")
    for key, path in result.get("artifacts", {}).items():
        print(f"- {key}: {path}")


if __name__ == "__main__":
    main()
