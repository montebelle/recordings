#!/usr/bin/env python3
"""Shared search and answer-generation helpers for recordings.

Implements hybrid retrieval (vector + BM25 via LanceDB FTS), reciprocal
rank fusion, adjacent chunk expansion, context deduplication, chat history
management, and query reformulation for follow-up questions.
"""

from __future__ import annotations

import json
import queue
import threading
import time as _time
from collections.abc import Iterator
from pathlib import Path

import lancedb
import requests as _requests


class ContextOverflowError(Exception):
    """Raised when the prompt exceeds the model's context window."""
    pass


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
import os
OLLAMA_URL = "http://localhost:11434"
EMBED_MODEL = "nomic-embed-text"
CHAT_MODEL = "gemma3:12b"  # Faster than qwen3:14b
_state_dir = Path(os.environ.get("RECORDINGS_STATE_DIR", Path(__file__).parent))
DB_PATH = _state_dir / "vectordb"
DEFAULT_TOP_K = 4  # reduced from 7 — CPU inference is too slow with large context
RERANK_FETCH_MULTIPLIER = 3  # fetch N * top_k from each search path

# Adjacent-chunk expansion
EXPAND_WINDOW = 0  # disabled — CPU can't handle the extra context in time

# Reciprocal Rank Fusion constant
RRF_K = 60

# Hierarchical retrieval
HIERARCHICAL_DOC_TOP_K = 10  # number of top document summaries to identify relevant sources
HIERARCHICAL_ENABLED = True  # set False to fall back to flat search

# No artificial context limits — let the LLM use its full context window

# Connection-pooled HTTP session with retry resilience
_session = _requests.Session()
_session.headers.update({"Content-Type": "application/json"})
# Limit pool so a hung connection doesn't block all subsequent requests
from requests.adapters import HTTPAdapter as _HTTPAdapter
_adapter = _HTTPAdapter(pool_connections=4, pool_maxsize=4, max_retries=1)
_session.mount("http://", _adapter)
_session.mount("https://", _adapter)

# Cached table handle — avoids reconnecting on every request
_table = None


# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = (
    "You are a helpful search assistant for an internal knowledge base of meeting "
    "recordings, offboarding documentation, emails, and project files.\n\n"
    "INSTRUCTIONS:\n"
    "- Answer using the CONTEXT provided below. Synthesize all relevant information.\n"
    "- Cite sources in brackets, e.g. [source: filename.txt].\n"
    "- When multiple sources discuss the same topic, combine them into a comprehensive answer.\n"
    "- Use bullet points and headers for structured answers.\n"
    "- Include dates, names, and specific details when available in the context.\n"
    "- Be thorough — extract and present all relevant information from the context."
)

REFORMULATE_PROMPT = (
    "Given the conversation history below, rewrite the user's latest question "
    "as a standalone search query that captures the full intent. "
    "Output ONLY the rewritten query, nothing else.\n\n"
)

COMPACT_PROMPT = (
    "Summarize this conversation between a user and a search assistant. "
    "Preserve key facts, names, dates, numbers, and decisions. "
    "Output ONLY the summary in 2-4 concise sentences, nothing else.\n\n"
)


# ---------------------------------------------------------------------------
# Ollama helpers (connection-pooled)
# ---------------------------------------------------------------------------

def ollama_models() -> list[dict]:
    """Return available Ollama chat models with context window sizes."""
    try:
        resp = _session.get(f"{OLLAMA_URL}/api/tags", timeout=10)
        resp.raise_for_status()
        models = resp.json().get("models", [])
        embed_keywords = {"embed", "nomic", "mxbai", "minilm", "bge"}
        result = []
        for m in models:
            name = m["name"]
            if any(kw in name.lower() for kw in embed_keywords):
                continue
            ctx = _get_context_length(name)
            result.append({"name": name, "context_length": ctx})
        result.sort(key=lambda x: x["name"])
        return result
    except Exception:
        return [{"name": CHAT_MODEL, "context_length": 0}]


_ctx_cache: dict[str, int] = {}


def _get_context_length(model_name: str) -> int:
    """Get the context window size for a model from Ollama (cached)."""
    if model_name in _ctx_cache:
        return _ctx_cache[model_name]
    try:
        resp = _session.post(
            f"{OLLAMA_URL}/api/show",
            json={"name": model_name},
            timeout=10,
        )
        resp.raise_for_status()
        model_info = resp.json().get("model_info", {})
        for key, value in model_info.items():
            if key.endswith(".context_length"):
                _ctx_cache[model_name] = int(value)
                return int(value)
    except Exception:
        pass
    _ctx_cache[model_name] = 0
    return 0


def ollama_embed(text: str) -> list[float]:
    """Get an embedding vector from Ollama (with retry)."""
    last_err = None
    for attempt in range(3):
        try:
            resp = _session.post(
                f"{OLLAMA_URL}/api/embeddings",
                json={"model": EMBED_MODEL, "prompt": text},
                timeout=180,  # generous for first model load on CPU
            )
            resp.raise_for_status()
            embedding = resp.json()["embedding"]
            # L2-normalize for cosine distance compatibility
            mag = sum(x * x for x in embedding) ** 0.5
            if mag > 0:
                embedding = [x / mag for x in embedding]
            return embedding
        except Exception as exc:
            last_err = exc
            if attempt < 2:
                _time.sleep(2)
    raise last_err  # type: ignore[misc]


def ollama_chat(prompt: str) -> str:
    """Generate a full response from Ollama (non-streaming, with retry)."""
    last_err = None
    for attempt in range(2):
        try:
            resp = _session.post(
                f"{OLLAMA_URL}/api/generate",
                json={"model": CHAT_MODEL, "prompt": prompt, "stream": False},
                timeout=300,  # 5 minutes for first model load
            )
            resp.raise_for_status()
            return resp.json()["response"]
        except Exception as exc:
            last_err = exc
            if attempt < 1:
                _time.sleep(2)
    raise last_err  # type: ignore[misc]



_STREAM_READ_TIMEOUT = 600   # seconds max silence between chunks (CPU needs time to process prompt)
_STREAM_HARD_TIMEOUT = 900   # seconds absolute wall-clock cap per request
_SENTINEL = object()         # marks end of stream in the queue


def _estimate_tokens(messages: list[dict]) -> int:
    """Rough token estimate: ~4 chars/token plus per-message overhead."""
    total_chars = sum(len(m.get("content", "")) for m in messages)
    return total_chars // 4 + len(messages) * 8


def ollama_chat_messages_stream(
    messages: list[dict],
    temperature: float = 0.3,
    model: str | None = None,
    think: bool | None = None,
) -> Iterator[str | dict]:
    """Stream tokens from Ollama /api/chat (multi-turn messages format).

    Yields str tokens, then a final dict with token usage stats.

    Uses a background thread + queue so that a hung iter_lines() call
    (known issue on Windows and macOS) cannot block forever — the main
    thread will time out and abandon the connection.
    """
    used_model = model or CHAT_MODEL
    options: dict = {"temperature": temperature, "num_predict": -1}
    if think is not None:
        options["think"] = think
    # Cap context length for CPU inference — large contexts are too slow without GPU.
    # Ollama's VRAM-based default (4096) is actually reasonable for CPU.
    ctx_len = _get_context_length(used_model)
    if ctx_len:
        # Size num_ctx to the actual prompt + a generation budget, so small
        # queries stay fast on CPU and big ones still fit. Round up to the
        # next power of two for cleaner KV-cache allocation.
        estimated = _estimate_tokens(messages)
        needed = estimated + 1024  # generation budget
        bucket = 2048
        while bucket < needed:
            bucket *= 2
        options["num_ctx"] = max(2048, min(ctx_len, bucket))

    # Use a separate session for this request so a hung connection
    # does not poison the shared pool for subsequent requests.
    stream_session = _requests.Session()
    stream_session.headers.update({"Content-Type": "application/json"})

    resp = stream_session.post(
        f"{OLLAMA_URL}/api/chat",
        json={
            "model": used_model,
            "messages": messages,
            "stream": True,
            "options": options,
            "truncate": False,
        },
        timeout=(120, _STREAM_READ_TIMEOUT),  # 2min connect for model loading on CPU
        stream=True,
    )
    # Detect context overflow before streaming begins
    if resp.status_code == 400:
        err_text = resp.text or ""
        if "context" in err_text.lower() or "too long" in err_text.lower():
            resp.close()
            stream_session.close()
            raise ContextOverflowError(
                "Conversation too long for model context window."
            )
    resp.raise_for_status()

    # Background thread reads from the streaming response and pushes
    # items into a queue.  The main thread pulls with a timeout.
    q: queue.Queue = queue.Queue()

    def _reader():
        try:
            for line in resp.iter_lines():
                if not line:
                    continue
                chunk = json.loads(line)
                token = chunk.get("message", {}).get("content", "")
                if token:
                    q.put(token)
                if chunk.get("done"):
                    q.put({
                        "_stats": True,
                        "prompt_tokens": chunk.get("prompt_eval_count", 0),
                        "completion_tokens": chunk.get("eval_count", 0),
                    })
                    break
        except Exception as exc:
            q.put(exc)
        finally:
            q.put(_SENTINEL)
            try:
                resp.close()
            except Exception:
                pass
            try:
                stream_session.close()
            except Exception:
                pass

    reader_thread = threading.Thread(target=_reader, daemon=True)
    reader_thread.start()

    deadline = _time.monotonic() + _STREAM_HARD_TIMEOUT

    while True:
        remaining = deadline - _time.monotonic()
        if remaining <= 0:
            resp.close()
            stream_session.close()
            raise TimeoutError("Ollama streaming response exceeded hard timeout")
        try:
            item = q.get(timeout=min(remaining, _STREAM_READ_TIMEOUT))
        except queue.Empty:
            resp.close()
            stream_session.close()
            raise TimeoutError("No data from Ollama within read timeout")
        if item is _SENTINEL:
            break
        if isinstance(item, Exception):
            raise item
        yield item


def summarize_conversation(history: list[dict], model: str | None = None) -> str:
    """Summarize conversation history for context compaction."""
    conv_text = "\n".join(
        f"{m['role'].upper()}: {m['content'][:500]}" for m in history
    )
    resp = _session.post(
        f"{OLLAMA_URL}/api/generate",
        json={
            "model": model or CHAT_MODEL,
            "prompt": f"{COMPACT_PROMPT}Conversation:\n{conv_text}\n\nSummary:",
            "stream": False,
            "options": {"temperature": 0.1, "num_predict": 300},
        },
        timeout=120,
    )
    resp.raise_for_status()
    return resp.json()["response"].strip()


# ---------------------------------------------------------------------------
# LanceDB table access
# ---------------------------------------------------------------------------

def get_table():
    """Open the recordings table from LanceDB (cached)."""
    global _table
    if _table is not None:
        return _table

    if not DB_PATH.exists():
        raise FileNotFoundError(f"Vector DB not found at {DB_PATH}. Run embed.py first.")

    db = lancedb.connect(str(DB_PATH))
    _table = db.open_table("recordings")
    return _table


def invalidate_table_cache():
    """Clear the cached table handle (call after re-embedding)."""
    global _table
    _table = None


# ---------------------------------------------------------------------------
# Hybrid retrieval: vector + BM25 with Reciprocal Rank Fusion
# ---------------------------------------------------------------------------

def _normalize_result(result: dict) -> dict:
    """Convert a raw LanceDB result to a clean dict."""
    return {
        "text": result["text"],
        "source": result["source"],
        "project": result["project"],
        "source_type": result["source_type"],
        "chunk_index": int(result.get("chunk_index", 0)),
        "distance": float(result.get("_distance", result.get("_score", 0.0))),
        "created_date": result.get("created_date", None),
        "level": result.get("level", "chunk"),
        "section_index": result.get("section_index", 0),
    }


def _rrf_merge(
    vector_results: list[dict],
    fts_results: list[dict],
    top_k: int,
) -> list[dict]:
    """Merge vector and FTS results using Reciprocal Rank Fusion."""
    scores: dict[str, float] = {}
    result_map: dict[str, dict] = {}

    def _key(r: dict) -> str:
        return f"{r['source']}::{r['chunk_index']}"

    for rank, r in enumerate(vector_results):
        nr = _normalize_result(r)
        k = _key(nr)
        scores[k] = scores.get(k, 0.0) + 1.0 / (RRF_K + rank + 1)
        if k not in result_map:
            result_map[k] = nr

    for rank, r in enumerate(fts_results):
        nr = _normalize_result(r)
        k = _key(nr)
        scores[k] = scores.get(k, 0.0) + 1.0 / (RRF_K + rank + 1)
        if k not in result_map:
            result_map[k] = nr

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [result_map[k] for k, _ in ranked[:top_k]]


def retrieve_chunks(query: str, top_k: int = DEFAULT_TOP_K) -> list[dict]:
    """Retrieve chunks via hybrid search (vector + BM25) with RRF fusion."""
    table = get_table()
    query_vector = ollama_embed(query)

    fetch_k = top_k * RERANK_FETCH_MULTIPLIER

    # 1. Vector search (filter to chunk level if hierarchy exists)
    try:
        vector_results = (
            table.search(query_vector)
            .metric("cosine")
            .where("level = 'chunk'")
            .limit(fetch_k)
            .to_list()
        )
    except Exception:
        # Fallback for tables without level column
        vector_results = (
            table.search(query_vector)
            .metric("cosine")
            .limit(fetch_k)
            .to_list()
        )

    # 2. FTS search (graceful fallback if no index)
    try:
        fts_results = (
            table.search(query, query_type="fts")
            .where("level = 'chunk'")
            .limit(fetch_k)
            .to_list()
        )
    except Exception:
        try:
            fts_results = (
                table.search(query, query_type="fts")
                .limit(fetch_k)
                .to_list()
            )
        except Exception:
            fts_results = []

    # 3. RRF fusion
    return _rrf_merge(vector_results, fts_results, top_k)


# ---------------------------------------------------------------------------
# Hierarchical retrieval
# ---------------------------------------------------------------------------

def _get_top_sources(query_vector: list[float], query: str, top_k: int) -> list[str]:
    """Search document-level summaries to identify the most relevant sources."""
    table = get_table()

    # Vector search on document summaries only
    try:
        doc_vec_results = (
            table.search(query_vector)
            .metric("cosine")
            .where("level = 'document'")
            .limit(top_k)
            .to_list()
        )
    except Exception:
        return []

    # FTS search on document summaries
    try:
        doc_fts_results = (
            table.search(query, query_type="fts")
            .where("level = 'document'")
            .limit(top_k)
            .to_list()
        )
    except Exception:
        doc_fts_results = []

    merged = _rrf_merge(doc_vec_results, doc_fts_results, top_k)
    return [r["source"] for r in merged]


def retrieve_chunks_hierarchical(
    query: str,
    top_k: int = DEFAULT_TOP_K,
) -> list[dict]:
    """Hierarchical retrieval: doc summaries → source filter → flat search within.

    Falls back to regular flat search if no document summaries exist.
    """
    table = get_table()

    # Check if hierarchy exists
    try:
        sample = (
            table.search()
            .where("level = 'document'")
            .limit(1)
            .to_list()
        )
        has_hierarchy = len(sample) > 0
    except Exception:
        has_hierarchy = False

    if not has_hierarchy:
        return retrieve_chunks(query, top_k=top_k)

    query_vector = ollama_embed(query)

    # Step 1: Find top relevant sources via document summaries
    top_sources = _get_top_sources(query_vector, query, top_k=HIERARCHICAL_DOC_TOP_K)

    if not top_sources:
        return retrieve_chunks(query, top_k=top_k)

    # Step 2: Build WHERE clause to restrict search to those sources
    escaped = [s.replace("'", "''") for s in top_sources]
    source_list = ", ".join(f"'{s}'" for s in escaped)
    where_clause = f"level = 'chunk' AND source IN ({source_list})"

    fetch_k = top_k * RERANK_FETCH_MULTIPLIER

    # Step 3: Vector search within filtered sources
    try:
        vector_results = (
            table.search(query_vector)
            .metric("cosine")
            .where(where_clause)
            .limit(fetch_k)
            .to_list()
        )
    except Exception:
        vector_results = []

    # Step 4: FTS search within filtered sources
    try:
        fts_results = (
            table.search(query, query_type="fts")
            .where(where_clause)
            .limit(fetch_k)
            .to_list()
        )
    except Exception:
        fts_results = []

    # If both empty, fall back to flat search
    if not vector_results and not fts_results:
        return retrieve_chunks(query, top_k=top_k)

    # Step 5: RRF merge
    return _rrf_merge(vector_results, fts_results, top_k)


# ---------------------------------------------------------------------------
# Adjacent chunk expansion
# ---------------------------------------------------------------------------

def _expand_adjacent(results: list[dict], table) -> list[dict]:
    """Expand retrieved chunks by pulling adjacent chunks from the same source."""
    expanded: dict[str, dict] = {}

    for r in results:
        source = r["source"]
        idx = r["chunk_index"]
        key = f"{source}::{idx}"
        if key not in expanded:
            expanded[key] = r

        for offset in range(-EXPAND_WINDOW, EXPAND_WINDOW + 1):
            if offset == 0:
                continue
            adj_idx = idx + offset
            if adj_idx < 0:
                continue
            adj_key = f"{source}::{adj_idx}"
            if adj_key in expanded:
                continue

            try:
                adj_results = (
                    table.search()
                    .where(f"source = '{source}' AND chunk_index = {adj_idx} AND level = 'chunk'")
                    .limit(1)
                    .to_list()
                )
                if adj_results:
                    adj = adj_results[0]
                    expanded[adj_key] = {
                        "text": adj["text"],
                        "source": adj["source"],
                        "project": adj["project"],
                        "source_type": adj["source_type"],
                        "chunk_index": int(adj["chunk_index"]),
                        "distance": -1.0,  # sentinel: expansion, not direct hit
                        "created_date": adj.get("created_date", None),
                    }
            except Exception:
                pass

    return list(expanded.values())


# ---------------------------------------------------------------------------
# Chunk deduplication and context building
# ---------------------------------------------------------------------------

def _remove_overlap(prev: str, curr: str, max_overlap_words: int = 80) -> str:
    """Remove overlapping prefix from curr that matches the suffix of prev."""
    prev_words = prev.split()
    curr_words = curr.split()

    best = 0
    for length in range(1, min(max_overlap_words, len(prev_words), len(curr_words)) + 1):
        if prev_words[-length:] == curr_words[:length]:
            best = length

    if best > 0:
        return " ".join(curr_words[best:])
    return curr


def _deduplicate_and_sort(chunks: list[dict]) -> list[dict]:
    """Sort chunks by source then chunk_index, merge overlapping text."""
    by_source: dict[str, list[dict]] = {}
    for c in chunks:
        by_source.setdefault(c["source"], []).append(c)

    result = []
    # Sort source groups by best (lowest) distance so most relevant appear first
    source_order = sorted(
        by_source.keys(),
        key=lambda s: min((c["distance"] for c in by_source[s] if c["distance"] >= 0), default=999),
    )
    for source in source_order:
        group = sorted(by_source[source], key=lambda x: x["chunk_index"])

        if not group:
            continue

        merged_texts = [group[0]["text"]]
        for i in range(1, len(group)):
            overlap_removed = _remove_overlap(group[i - 1]["text"], group[i]["text"])
            merged_texts.append(overlap_removed)

        merged = {
            "text": "\n\n".join(merged_texts),
            "source": source,
            "project": group[0]["project"],
            "source_type": group[0]["source_type"],
            "chunk_index": group[0]["chunk_index"],
            "distance": min(
                (c["distance"] for c in group if c["distance"] >= 0),
                default=0.0,
            ),
            "created_date": group[0].get("created_date"),
        }
        result.append(merged)

    return result


def build_context(results: list[dict]) -> str:
    """Join retrieved (and expanded) chunks into a prompt context block."""
    deduped = _deduplicate_and_sort(results)
    parts = []
    for r in deduped:
        date = r.get("created_date")
        header = f"[Source: {r['source']} | Date: {date}]" if date else f"[Source: {r['source']}]"
        parts.append(f"{header}\n{r['text']}")
    return "\n\n---\n\n".join(parts)




# ---------------------------------------------------------------------------
# Query reformulation for follow-up questions
# ---------------------------------------------------------------------------

_FOLLOW_UP_PRONOUNS = {"it", "that", "this", "them", "they", "those", "its", "these"}


def _reformulate_query(query: str, history: list[dict] | None) -> str:
    """Reformulate a follow-up query into a standalone search question."""
    if not history or len(history) < 2:
        return query

    words = set(query.lower().split())
    short = len(words) < 6
    has_pronoun = bool(words & _FOLLOW_UP_PRONOUNS)

    if not short and not has_pronoun:
        return query

    recent = history[-4:]
    context_str = "\n".join(
        f"{m['role']}: {m['content'][:200]}" for m in recent
    )

    prompt = (
        f"{REFORMULATE_PROMPT}"
        f"Conversation:\n{context_str}\n\n"
        f"Latest question: {query}\n\nStandalone query:"
    )

    try:
        reformulated = ollama_chat(prompt).strip()
        if reformulated and len(reformulated) < 500:
            return reformulated
    except Exception:
        pass

    return query


# ---------------------------------------------------------------------------
# Prompt / message building
# ---------------------------------------------------------------------------

def _build_prompt(query: str, context: str) -> str:
    """Build the RAG answer prompt (legacy, for non-chat endpoint)."""
    return (
        "Based on the following excerpts from meeting recordings, "
        f"answer this question: {query}\n\n"
        f"CONTEXT:\n{context}\n\n"
        "Provide a clear, detailed answer based only on the information above. "
        "Reference which source(s) the information comes from."
    )


def _build_messages(
    query: str,
    context: str,
    history: list[dict] | None = None,
    summary: str | None = None,
) -> list[dict]:
    """Build the chat messages array for multi-turn RAG."""
    system_content = f"{SYSTEM_PROMPT}\n\nCONTEXT:\n{context}"
    if summary:
        system_content += f"\n\nPREVIOUS CONVERSATION SUMMARY:\n{summary}"
    messages = [
        {"role": "system", "content": system_content},
    ]
    if history:
        for msg in history:
            messages.append({"role": msg["role"], "content": msg["content"]})
    messages.append({"role": "user", "content": query})
    return messages


# ---------------------------------------------------------------------------
# Answer generation
# ---------------------------------------------------------------------------

def answer_query(query: str, top_k: int = DEFAULT_TOP_K) -> dict:
    """Run retrieval and answer generation for a user query."""
    results = retrieve_chunks(query, top_k=top_k)
    if not results:
        return {"query": query, "results": [], "answer": ""}

    table = get_table()
    expanded = _expand_adjacent(results, table)
    context = build_context(expanded)
    prompt = _build_prompt(query, context)
    answer = ollama_chat(prompt)
    return {"query": query, "results": results, "answer": answer}


def answer_query_stream(
    query: str,
    top_k: int = DEFAULT_TOP_K,
    history: list[dict] | None = None,
    temperature: float = 0.3,
    model: str | None = None,
    think: bool | None = None,
    summary: str | None = None,
) -> Iterator[dict]:
    """Run retrieval then stream the answer token-by-token.

    Yields dicts:
      {"type": "sources", "results": [...]}   — once, with retrieved chunks
      {"type": "token",   "token": "..."}     — for each streamed token
      {"type": "done"}                        — final message
    """
    # Reformulate follow-up questions into standalone queries
    search_query = _reformulate_query(query, history)

    if HIERARCHICAL_ENABLED:
        results = retrieve_chunks_hierarchical(search_query, top_k=top_k)
    else:
        results = retrieve_chunks(search_query, top_k=top_k)
    yield {"type": "sources", "results": results}

    if not results:
        yield {"type": "done"}
        return

    # Expand with adjacent chunks for richer context
    table = get_table()
    expanded = _expand_adjacent(results, table)
    context = build_context(expanded)
    messages = _build_messages(query, context, history, summary=summary)

    token_stats = {}
    for item in ollama_chat_messages_stream(messages, temperature, model=model, think=think):
        if isinstance(item, dict) and item.get("_stats"):
            token_stats = item
        else:
            yield {"type": "token", "token": item}

    done_msg = {"type": "done"}
    if token_stats:
        done_msg["prompt_tokens"] = token_stats.get("prompt_tokens", 0)
        done_msg["completion_tokens"] = token_stats.get("completion_tokens", 0)
    yield done_msg
