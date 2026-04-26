"""Generate hierarchical summaries (section + document level) for LanceDB.

Reads existing chunk records from the 'recordings' table, groups them by
source, generates section summaries (every SECTION_SIZE chunks) and a
document summary (from section summaries), then writes them back as new
rows with level='section' and level='document'.

Supports incremental mode via a separate summary manifest.
"""

from __future__ import annotations

import hashlib
import json
import re as _re
import time
from collections.abc import Callable
from pathlib import Path

import lancedb
import requests as _requests

try:
    from .embed import (
        DB_PATH, get_embedding, create_fts_index,
        SECTION_SIZE, LEVEL_CHUNK, LEVEL_SECTION, LEVEL_DOCUMENT,
    )
    from .search_core import invalidate_table_cache
except ImportError:
    from embed import (
        DB_PATH, get_embedding, create_fts_index,
        SECTION_SIZE, LEVEL_CHUNK, LEVEL_SECTION, LEVEL_DOCUMENT,
    )
    from search_core import invalidate_table_cache

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

OLLAMA_URL = "http://localhost:11434"
SUMMARY_MODEL = "qwen3:14b"
SUMMARY_MANIFEST_PATH = DB_PATH / "summary_manifest.json"

MAX_SUMMARY_INPUT_CHARS = 12_000   # max chars per LLM summarization call
MAX_DOC_SUMMARY_INPUT_CHARS = 16_000  # max chars for doc-level summary input
MAX_SECTIONS_PER_DOC = 200  # cap sections for very large docs
MAX_CHUNKS_FOR_SUMMARY = 100  # skip summarization for sources with more chunks (tabular data)

_noop: Callable[[dict], None] = lambda d: None

# HTTP session for Ollama
_session = _requests.Session()
_session.headers.update({"Content-Type": "application/json"})

# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

SECTION_SUMMARY_PROMPT = (
    "You are summarizing a section of a document or meeting transcript for "
    "use in a search index. Write a concise summary (3-5 sentences) capturing "
    "the main topics, decisions, and key information. Be specific — include "
    "names, dates, numbers, and technical terms when present. "
    "Output ONLY the summary, nothing else.\n\n"
    "TEXT:\n{text}\n\nSUMMARY:"
)

DOCUMENT_SUMMARY_PROMPT = (
    "You are summarizing an entire document or meeting recording for use in "
    "a search index. Write a concise summary (4-8 sentences) covering the "
    "overall purpose, main topics discussed, key decisions made, and important "
    "technical details. Be specific — include names, dates, numbers, project "
    "names, and technical terms. "
    "Output ONLY the summary, nothing else.\n\n"
    "SECTION SUMMARIES:\n{text}\n\nDOCUMENT SUMMARY:"
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

OLLAMA_CONNECT_TIMEOUT = 60   # seconds to establish connection
OLLAMA_READ_TIMEOUT = 180     # seconds max silence between chunks (covers model load + TTFT)
OLLAMA_HARD_TIMEOUT = 300     # seconds absolute wall-clock cap per call


def _unload_ollama_model(model: str) -> None:
    """Ask Ollama to unload a specific model to free GPU memory."""
    try:
        _requests.post(
            f"{OLLAMA_URL}/api/generate",
            json={"model": model, "keep_alive": 0},
            timeout=10,
        )
    except Exception:
        pass


def _preload_ollama_model(model: str) -> bool:
    """Preload a model into Ollama and wait until it's ready.

    Returns True if the model is loaded and responding.
    """
    # First unload any other models to free GPU
    try:
        resp = _requests.get(f"{OLLAMA_URL}/api/ps", timeout=5)
        if resp.status_code == 200:
            for m in resp.json().get("models", []):
                name = m.get("name", "")
                if name and name != model:
                    _unload_ollama_model(name)
                    time.sleep(2)
    except Exception:
        pass

    # Send a tiny prompt to force model load
    try:
        resp = _requests.post(
            f"{OLLAMA_URL}/api/generate",
            json={
                "model": model,
                "prompt": "hi",
                "stream": False,
                "think": False,
                "options": {"num_predict": 1},
            },
            timeout=120,
        )
        return resp.status_code == 200
    except Exception as e:
        print(f"  ⚠ Failed to preload {model}: {e}")
        return False


def _call_ollama_summarize(prompt: str, retries: int = 3) -> str | None:
    """Call Ollama /api/generate with robust timeout handling.

    Uses a concurrent.futures thread with a hard timeout to ensure
    we never block indefinitely — even if resp.close() fails to
    unblock iter_lines() (known macOS issue).
    """
    from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeout

    def _do_request() -> str | None:
        resp = _session.post(
            f"{OLLAMA_URL}/api/generate",
            json={
                "model": SUMMARY_MODEL,
                "prompt": prompt,
                "stream": True,
                "think": False,
                "options": {
                    "temperature": 0.1,
                    "num_predict": 512,
                    "num_ctx": 4096,
                },
            },
            timeout=(OLLAMA_CONNECT_TIMEOUT, OLLAMA_READ_TIMEOUT),
            stream=True,
        )
        resp.raise_for_status()
        text_parts: list[str] = []
        for line in resp.iter_lines():
            if not line:
                continue
            chunk = json.loads(line)
            text_parts.append(chunk.get("response", ""))
            if chunk.get("done"):
                break
        text = "".join(text_parts).strip()
        text = _re.sub(r"<think>.*?</think>", "", text, flags=_re.DOTALL).strip()
        return text if text else None

    for attempt in range(retries):
        try:
            with ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(_do_request)
                result = future.result(timeout=OLLAMA_HARD_TIMEOUT)
                return result
        except FuturesTimeout:
            print(f"  ⚠ Ollama call timed out (attempt {attempt + 1}/{retries})")
            # Preload model again to recover from stuck state
            _preload_ollama_model(SUMMARY_MODEL)
        except Exception as e:
            print(f"  ⚠ Ollama call failed (attempt {attempt + 1}/{retries}): {e}")
            if attempt < retries - 1:
                time.sleep(3)
                _preload_ollama_model(SUMMARY_MODEL)
                continue
    return None


def _truncate_text(text: str, max_chars: int) -> str:
    """Truncate text to max_chars, trying to break at a sentence boundary."""
    if len(text) <= max_chars:
        return text
    truncated = text[:max_chars]
    last_period = max(truncated.rfind(". "), truncated.rfind(".\n"))
    if last_period > max_chars * 0.7:
        return truncated[: last_period + 1]
    return truncated


def _source_hash(chunks: list[dict]) -> str:
    """Hash a source's chunk texts to detect content changes."""
    combined = "".join(c["text"] for c in chunks)
    return hashlib.md5(combined.encode()).hexdigest()


def _load_summary_manifest() -> dict[str, str]:
    if SUMMARY_MANIFEST_PATH.exists():
        try:
            return json.loads(SUMMARY_MANIFEST_PATH.read_text())
        except Exception:
            return {}
    return {}


def _save_summary_manifest(manifest: dict[str, str]) -> None:
    SUMMARY_MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_MANIFEST_PATH.write_text(json.dumps(manifest, indent=2))


# ---------------------------------------------------------------------------
# Per-source summarization
# ---------------------------------------------------------------------------

def summarize_source(
    source: str,
    chunks: list[dict],
    project: str,
    source_type: str,
    created_date: str | None,
) -> list[dict]:
    """Generate section and document summary records for one source file.

    Returns records ready for insertion (vectors set to None — caller embeds).
    """
    records: list[dict] = []

    # Group chunks into sections
    sections: list[list[dict]] = []
    for i in range(0, len(chunks), SECTION_SIZE):
        sections.append(chunks[i : i + SECTION_SIZE])

    # For very large docs, sample sections for the doc summary
    is_sampled = len(sections) > MAX_SECTIONS_PER_DOC
    if is_sampled:
        step = len(sections) // MAX_SECTIONS_PER_DOC
        sampled_indices = set(range(0, len(sections), step))
    else:
        sampled_indices = set(range(len(sections)))

    section_summaries: list[tuple[int, str]] = []  # (section_idx, summary_text)

    for section_idx, section_chunks in enumerate(sections):
        section_text = "\n\n".join(c["text"] for c in section_chunks)
        section_text = _truncate_text(section_text, MAX_SUMMARY_INPUT_CHARS)

        prompt = SECTION_SUMMARY_PROMPT.format(text=section_text)
        summary_text = _call_ollama_summarize(prompt)

        if not summary_text:
            # Fallback: use first 500 chars of concatenated text
            summary_text = section_text[:500]

        section_summaries.append((section_idx, summary_text))
        records.append({
            "text": summary_text,
            "vector": None,
            "source": source,
            "project": project,
            "source_type": source_type,
            "chunk_index": section_idx,
            "level": LEVEL_SECTION,
            "section_index": section_idx,
            "created_date": created_date,
        })

    # Build document summary from section summaries (use sampled subset for large docs)
    doc_sections = [
        (idx, text)
        for idx, text in section_summaries
        if idx in sampled_indices
    ]
    all_section_text = "\n\n---\n\n".join(
        f"Section {idx + 1}: {text}" for idx, text in doc_sections
    )
    if is_sampled:
        all_section_text = (
            "Note: This is a large document. The section summaries below "
            "are a representative sample.\n\n" + all_section_text
        )
    all_section_text = _truncate_text(all_section_text, MAX_DOC_SUMMARY_INPUT_CHARS)

    doc_prompt = DOCUMENT_SUMMARY_PROMPT.format(text=all_section_text)
    doc_summary = _call_ollama_summarize(doc_prompt)

    if not doc_summary:
        # Fallback: concatenate first sentence of each section summary
        doc_summary = " ".join(
            text.split(".")[0] + "." for _, text in section_summaries[:5] if text
        )

    records.append({
        "text": doc_summary,
        "vector": None,
        "source": source,
        "project": project,
        "source_type": source_type,
        "chunk_index": -1,
        "level": LEVEL_DOCUMENT,
        "section_index": -1,
        "created_date": created_date,
    })

    return records


# ---------------------------------------------------------------------------
# Main pipeline function
# ---------------------------------------------------------------------------

def run_summarize(
    recordings_dir: Path | None = None,
    full_rebuild: bool = False,
    progress_cb: Callable[[dict], None] = _noop,
) -> None:
    """Generate hierarchical summaries and write them back to the recordings table.

    Runs in two phases to avoid GPU model thrashing:
    1. Generate all summary text using Qwen (summary model)
    2. Unload Qwen, then embed all summaries using nomic-embed-text
    """
    recordings_dir = recordings_dir or Path(__file__).parent

    if not DB_PATH.exists():
        progress_cb({
            "step": "summarize", "status": "error",
            "detail": "Vector DB not found. Run embed first.",
        })
        return

    progress_cb({"step": "summarize", "status": "loading"})

    db = lancedb.connect(str(DB_PATH))
    table = db.open_table("recordings")
    df = table.to_pandas()

    # Separate chunks from existing summaries
    has_level = "level" in df.columns
    if has_level:
        chunks_df = df[df["level"] == LEVEL_CHUNK].copy()
    else:
        chunks_df = df.copy()

    # Group chunks by source
    sources_grouped: dict[str, list[dict]] = {}
    for _, row in chunks_df.iterrows():
        src = row["source"]
        sources_grouped.setdefault(src, []).append(dict(row))

    for src in sources_grouped:
        sources_grouped[src].sort(key=lambda r: r["chunk_index"])

    # Determine which sources need re-summarizing
    old_manifest = {} if full_rebuild else _load_summary_manifest()
    new_manifest: dict[str, str] = {} if full_rebuild else dict(old_manifest)
    sources_to_summarize: list[str] = []

    for src, src_chunks in sources_grouped.items():
        h = _source_hash(src_chunks)
        if full_rebuild or src not in old_manifest or old_manifest[src] != h:
            sources_to_summarize.append(src)
        else:
            new_manifest[src] = h

    # Clean up manifest entries for sources no longer in the DB
    valid_sources = set(sources_grouped.keys())
    new_manifest = {k: v for k, v in new_manifest.items() if k in valid_sources}

    if not sources_to_summarize and not full_rebuild:
        progress_cb({
            "step": "summarize", "status": "skipped",
            "detail": "All sources already summarized.",
        })
        _save_summary_manifest(new_manifest)
        return

    progress_cb({
        "step": "summarize", "status": "scanning",
        "total": len(sources_to_summarize),
        "detail": f"Summarizing {len(sources_to_summarize)} sources",
    })

    # For full rebuild, delete all existing summary records upfront
    if full_rebuild and has_level:
        try:
            table.delete(f'level != "{LEVEL_CHUNK}"')
        except Exception:
            pass

    total = len(sources_to_summarize)
    total_new_summaries = 0

    # -----------------------------------------------------------------------
    # PHASE 1: Generate all summary text with Qwen (no embedding calls)
    # -----------------------------------------------------------------------
    print(f"  Phase 1: Generating summaries for {total} sources with {SUMMARY_MODEL}...")
    _preload_ollama_model(SUMMARY_MODEL)

    # Collect all summary records per source (text only, no vectors yet)
    all_source_records: list[tuple[str, list[dict]]] = []

    for idx, source in enumerate(sources_to_summarize, 1):
        src_chunks = sources_grouped[source]
        first = src_chunks[0]

        n_chunks = len(src_chunks)
        n_sections = (n_chunks + SECTION_SIZE - 1) // SECTION_SIZE

        # Skip large tabular data sources — embeddings make them searchable,
        # but hierarchical LLM summaries are not useful for raw data rows.
        if n_chunks > MAX_CHUNKS_FOR_SUMMARY:
            progress_cb({
                "step": "summarize", "status": "skipped",
                "file": source, "current": idx, "total": total,
                "message": f"summarize [{idx}/{total}] SKIP {source} ({n_chunks} chunks > {MAX_CHUNKS_FOR_SUMMARY} limit)",
            })
            # Mark as done in manifest so we don't revisit
            new_manifest[source] = "skipped:too_many_chunks"
            _save_summary_manifest(new_manifest)
            continue

        progress_cb({
            "step": "summarize", "status": "processing",
            "file": source, "current": idx, "total": total,
            "message": f"summarize [{idx}/{total}] {source} ({n_chunks} chunks, {n_sections} sections)",
        })

        summary_records = summarize_source(
            source=source,
            chunks=src_chunks,
            project=first.get("project", ""),
            source_type=first.get("source_type", "transcript"),
            created_date=first.get("created_date", None),
        )

        all_source_records.append((source, summary_records))

    # -----------------------------------------------------------------------
    # PHASE 2: Unload Qwen, embed all summaries with nomic-embed-text
    # -----------------------------------------------------------------------
    print(f"  Phase 2: Embedding {sum(len(recs) for _, recs in all_source_records)} summaries...")
    _unload_ollama_model(SUMMARY_MODEL)
    time.sleep(3)

    for idx, (source, summary_records) in enumerate(all_source_records, 1):
        src_chunks = sources_grouped[source]

        embedded_records: list[dict] = []
        for rec in summary_records:
            vector = get_embedding(rec["text"])
            if vector is not None:
                rec["vector"] = vector
                embedded_records.append(rec)

        if embedded_records:
            try:
                table.delete(
                    f'source = "{source.replace(chr(34), "")}" '
                    f'AND level != "{LEVEL_CHUNK}"'
                )
            except Exception:
                pass
            table.add(embedded_records)
            total_new_summaries += len(embedded_records)

        # Save manifest after each source so restarts skip completed work
        new_manifest[source] = _source_hash(src_chunks)
        _save_summary_manifest(new_manifest)

        progress_cb({
            "step": "summarize", "status": "embedded",
            "file": source, "current": idx, "total": total,
            "summaries": len(embedded_records),
            "message": f"embedded [{idx}/{total}] {source}",
        })

    # Rebuild FTS index once at the end
    create_fts_index(DB_PATH)
    invalidate_table_cache()

    progress_cb({
        "step": "summarize", "status": "done",
        "processed": len(sources_to_summarize),
        "new_summaries": total_new_summaries,
    })
