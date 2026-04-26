#!/usr/bin/env python3
"""Semantic search over recording transcripts and notes."""

import argparse
import sys

try:
    from .search_core import DEFAULT_TOP_K, answer_query
except ImportError:
    from search_core import DEFAULT_TOP_K, answer_query


def main():
    parser = argparse.ArgumentParser(description="Search recording knowledge base")
    parser.add_argument("query", help="Search query")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help="Number of chunks to retrieve")
    args = parser.parse_args()

    try:
        response = answer_query(args.query, top_k=args.top_k)
    except FileNotFoundError as exc:
        print(exc)
        sys.exit(1)
    except Exception as exc:
        print(f"Search failed: {exc}")
        sys.exit(1)

    results = response["results"]
    if not results:
        print("No results found.")
        sys.exit(0)

    print(f"Found {len(results)} relevant chunks:\n")
    for i, result in enumerate(results, 1):
        print(f"  [{i}] {result['source']} (distance: {result['distance']:.4f})")

    print("\nGenerating answer...\n")
    print(response["answer"])


if __name__ == "__main__":
    main()
