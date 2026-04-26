#!/usr/bin/env python3
"""MCP server for semantic search over recording transcripts and notes.

Exposes a 'search_recordings' tool that queries the LanceDB vector store
and returns relevant chunks. Designed for use with Continue.dev.
"""

import json
import sys
import os
import urllib.request
from pathlib import Path

OLLAMA_URL = "http://localhost:11434/api/embeddings"
EMBED_MODEL = "nomic-embed-text"
_state_dir = Path(os.environ.get("RECORDINGS_STATE_DIR", Path(__file__).parent))
DB_PATH = _state_dir / "vectordb"


def get_embedding(text: str) -> list[float]:
    payload = json.dumps({"model": EMBED_MODEL, "prompt": text}).encode()
    req = urllib.request.Request(
        OLLAMA_URL,
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req) as resp:
        return json.loads(resp.read())["embedding"]


def search(query: str, top_k: int = 5) -> list[dict]:
    try:
        from search_core import retrieve_chunks
    except ImportError:
        from .search_core import retrieve_chunks
    return retrieve_chunks(query, top_k=top_k)


def handle_request(request: dict) -> dict:
    method = request.get("method")
    req_id = request.get("id")

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": "recording-search", "version": "1.0.0"},
            },
        }

    if method == "notifications/initialized":
        return None

    if method == "tools/list":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "tools": [
                    {
                        "name": "search_recordings",
                        "description": (
                            "Search across all recording transcripts and notes. "
                            "Use this to find information from meeting recordings, "
                            "knowledge transfer sessions, and offboarding notes."
                        ),
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "query": {
                                    "type": "string",
                                    "description": "The search query",
                                },
                                "top_k": {
                                    "type": "integer",
                                    "description": "Number of results (default: 5)",
                                    "default": 5,
                                },
                            },
                            "required": ["query"],
                        },
                    }
                ]
            },
        }

    if method == "tools/call":
        args = request.get("params", {}).get("arguments", {})
        query = args.get("query", "")
        top_k = args.get("top_k", 5)

        try:
            results = search(query, top_k)
            output_parts = []
            for i, r in enumerate(results, 1):
                date = r.get("created_date")
                meta = f"date: {date}, distance: {r['distance']}" if date else f"distance: {r['distance']}"
                output_parts.append(
                    f"[{i}] {r['source']} ({meta})\n{r['text']}"
                )
            content = "\n\n---\n\n".join(output_parts)
        except Exception as e:
            content = f"Error searching: {e}"

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "content": [{"type": "text", "text": content}],
                "isError": False,
            },
        }

    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Unknown method: {method}"},
    }


def main():
    """Run MCP server over stdio."""
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue

        try:
            request = json.loads(line)
        except json.JSONDecodeError:
            continue

        response = handle_request(request)
        if response is not None:
            sys.stdout.write(json.dumps(response) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
