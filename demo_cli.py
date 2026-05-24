from __future__ import annotations

import argparse
from pathlib import Path

from rich import print

from src.rag_option_b.chunking import chunk_documents
from src.rag_option_b.embeddings import build_embedder
from src.rag_option_b.generator import generate_grounded_answer
from src.rag_option_b.ingest import load_documents
from src.rag_option_b.retrieval import HybridRetriever


def build_index(data_dir: Path, chunking: str, embedding: str) -> HybridRetriever:
    docs = load_documents(data_dir)
    chunks = chunk_documents(docs, strategy=chunking)
    return HybridRetriever(chunks=chunks, embedder=build_embedder(embedding))


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive demo for Option B RAG")
    parser.add_argument("--data-dir", default="data/docs")
    parser.add_argument("--chunking", default="fixed", choices=["fixed", "sentence_window"])
    parser.add_argument("--embedding", default="tfidf", choices=["tfidf", "hashing_svd"])
    parser.add_argument("--mode", default="vector", choices=["vector", "hybrid"])
    parser.add_argument("--rerank", action="store_true", help="Enable lexical overlap reranking")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    index = build_index(Path(args.data_dir), args.chunking, args.embedding)
    print(
        f"[green]Loaded index[/green] | chunking={args.chunking}, embedding={args.embedding}, mode={args.mode}, rerank={args.rerank}"
    )
    print("Type a question. Type 'exit' to stop.")

    while True:
        query = input("\nQuery> ").strip()
        if not query or query.lower() in {"exit", "quit"}:
            break

        retrieved = index.search(query, top_k=args.top_k, mode=args.mode, rerank=args.rerank)
        answer = generate_grounded_answer(query, retrieved)

        print("\n[bold]Answer[/bold]")
        print(answer)

        print("\n[bold]Top retrieved chunks[/bold]")
        for i, item in enumerate(retrieved, start=1):
            preview = item.text[:120].replace("\n", " ")
            print(f"{i}. {item.chunk_id} ({item.score:.3f}) -> {preview}...")


if __name__ == "__main__":
    main()
