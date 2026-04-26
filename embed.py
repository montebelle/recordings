#!/usr/bin/env python3
"""Embed transcripts and notes into a LanceDB vector store.

Chunks text, generates embeddings via Ollama (nomic-embed-text),
and stores them in a local LanceDB database for semantic search.

Supports incremental mode (default): only new or modified files are
re-embedded.  Use --full to rebuild the entire index.
"""

import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import lancedb
import requests as _requests

try:
    from Recordings.pipeline import extract_date, _find_original_file
except ImportError:
    from pipeline import extract_date, _find_original_file

OLLAMA_URL = "http://localhost:11434/api/embeddings"
EMBED_MODEL = "nomic-embed-text"
CHUNK_TARGET = 500  # target words per chunk
CHUNK_MIN = 200  # minimum words before starting a new chunk
CHUNK_MAX = 700  # hard max words per chunk
OVERLAP_SENTENCES = 2  # number of trailing sentences to repeat as overlap
import os
_state_dir = Path(os.environ.get("RECORDINGS_STATE_DIR", Path(__file__).parent))
DB_PATH = _state_dir / "vectordb"
MANIFEST_PATH = DB_PATH / "manifest.json"
EMBED_WORKERS = 1  # sequential — Ollama handles one embedding at a time
MAX_CHUNK_CHARS = 2000  # nomic-embed-text has 8192 token limit; dense data tokenizes ~1 char/token

# Hierarchical retrieval levels
LEVEL_CHUNK = "chunk"
LEVEL_SECTION = "section"
LEVEL_DOCUMENT = "document"
SECTION_SIZE = 5  # chunks per section group

# Connection-pooled HTTP session for Ollama
_session = _requests.Session()
_session.headers.update({"Content-Type": "application/json"})

# Email header pattern
_EMAIL_HEADER_RE = re.compile(
    r"^(Subject|From|To|Cc|Date|Sent|Received):\s", re.IGNORECASE
)

# Sentence-ending punctuation followed by space + uppercase (or end of string)
_SENTENCE_SPLIT_RE = re.compile(
    r"(?<=[.!?])\s+(?=[A-Z\"\'])|(?<=[.!?])\s*$", re.MULTILINE
)


# ---------------------------------------------------------------------------
# Sentence-aware chunking
# ---------------------------------------------------------------------------

def _split_sentences(text: str) -> list[str]:
    """Split text into sentences using regex."""
    parts = _SENTENCE_SPLIT_RE.split(text)
    return [s.strip() for s in parts if s and s.strip()]


def _is_email_header(line: str) -> bool:
    return bool(_EMAIL_HEADER_RE.match(line))


def _extract_email_header(text: str) -> tuple[str, str]:
    """Separate email header block from body. Returns (header, body)."""
    lines = text.split("\n")
    header_lines = []
    for i, line in enumerate(lines):
        if _is_email_header(line) or (header_lines and line.startswith("  ")):
            header_lines.append(line)
        elif header_lines:
            # End of headers
            body = "\n".join(lines[i:]).strip()
            return "\n".join(header_lines), body
        else:
            break
    return "", text


def chunk_text(text: str, chunk_size: int = CHUNK_TARGET, overlap: int = OVERLAP_SENTENCES) -> list[str]:
    """Split text into sentence-aware overlapping chunks.

    Accumulates sentences until the target word count (400-600 words),
    then starts a new chunk with the last `overlap` sentences carried over.
    Email headers are kept attached to the first chunk of the body.
    """
    text = text.strip()
    if not text:
        return []

    words = text.split()
    if len(words) <= CHUNK_MAX:
        return [text]

    # Check for email header and keep it attached
    header, body = _extract_email_header(text)

    sentences = _split_sentences(body)
    if not sentences:
        return [text]

    chunks = []
    current_sentences: list[str] = []
    current_word_count = 0

    for sent in sentences:
        sent_words = len(sent.split())

        # If a single sentence exceeds CHUNK_MAX, split it by words
        if sent_words > CHUNK_MAX:
            # Flush current accumulator first
            if current_sentences:
                chunk_text_str = " ".join(current_sentences)
                if header and not chunks:
                    chunk_text_str = header + "\n\n" + chunk_text_str
                chunks.append(chunk_text_str)
                current_sentences = current_sentences[-overlap:] if overlap else []
                current_word_count = sum(len(s.split()) for s in current_sentences)

            # Split the long sentence into word-based pieces
            w = sent.split()
            for i in range(0, len(w), chunk_size):
                piece = " ".join(w[i : i + chunk_size])
                if header and not chunks:
                    piece = header + "\n\n" + piece
                chunks.append(piece)
            continue

        # Would adding this sentence exceed the max?
        if current_word_count + sent_words > CHUNK_MAX and current_word_count >= CHUNK_MIN:
            chunk_text_str = " ".join(current_sentences)
            if header and not chunks:
                chunk_text_str = header + "\n\n" + chunk_text_str
            chunks.append(chunk_text_str)

            # Overlap: carry last N sentences into next chunk
            current_sentences = current_sentences[-overlap:] if overlap else []
            current_word_count = sum(len(s.split()) for s in current_sentences)

        current_sentences.append(sent)
        current_word_count += sent_words

    # Flush remaining
    if current_sentences:
        chunk_text_str = " ".join(current_sentences)
        if header and not chunks:
            chunk_text_str = header + "\n\n" + chunk_text_str
        chunks.append(chunk_text_str)

    return chunks


# ---------------------------------------------------------------------------
# Embedding
# ---------------------------------------------------------------------------

def get_embedding(text: str, retries: int = 2) -> list[float] | None:
    """Get embedding vector from Ollama.  Returns None on persistent failure."""
    # Collapse whitespace runs (tabs, repeated spaces) that inflate token count
    text = re.sub(r"[\t ]+", " ", text).strip()
    if not text:
        return None
    if len(text) > MAX_CHUNK_CHARS:
        text = text[:MAX_CHUNK_CHARS]

    for attempt in range(retries):
        try:
            resp = _session.post(
                OLLAMA_URL,
                json={"model": EMBED_MODEL, "prompt": text},
                timeout=120,
            )
            if resp.status_code != 200:
                body = resp.text[:200]
                raise Exception(f"HTTP {resp.status_code}: {body}")
            embedding = resp.json()["embedding"]
            # L2-normalize for cosine distance compatibility
            mag = sum(x * x for x in embedding) ** 0.5
            if mag > 0:
                embedding = [x / mag for x in embedding]
            return embedding
        except Exception as e:
            if attempt < retries - 1:
                time.sleep(2)
                continue
            print(f"  ⚠ Embedding failed after {retries} attempts ({len(text)} chars): {e}")
            return None


def _embed_chunks(chunks: list[str]) -> list[list[float] | None]:
    """Embed a list of chunks in parallel.  Returns None for failed chunks."""
    vectors: list[list[float] | None] = [None] * len(chunks)

    with ThreadPoolExecutor(max_workers=EMBED_WORKERS) as pool:
        future_to_idx = {pool.submit(get_embedding, chunk): i for i, chunk in enumerate(chunks)}
        for future in as_completed(future_to_idx):
            idx = future_to_idx[future]
            try:
                vectors[idx] = future.result()
            except Exception as e:
                print(f"  ⚠ Chunk {idx} embedding error: {e}")
                vectors[idx] = None

    return vectors


# ---------------------------------------------------------------------------
# FTS index
# ---------------------------------------------------------------------------

def create_fts_index(db_path: Path = DB_PATH) -> None:
    """Create (or replace) a full-text search index on the recordings table."""
    db = lancedb.connect(str(db_path))
    table = db.open_table("recordings")
    table.create_fts_index(
        "text",
        replace=True,
        stem=True,
        remove_stop_words=True,
        lower_case=True,
    )
    print("  FTS index created.")


# ---------------------------------------------------------------------------
# Manifest helpers
# ---------------------------------------------------------------------------

def _load_manifest() -> dict[str, float]:
    """Load the manifest of previously embedded files {relative_path: mtime}."""
    if MANIFEST_PATH.exists():
        return json.loads(MANIFEST_PATH.read_text())
    return {}


def _save_manifest(manifest: dict[str, float]):
    """Persist the manifest to disk."""
    DB_PATH.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    full_rebuild = "--full" in sys.argv

    recordings_dir = Path(__file__).parent

    # Collect all source files
    transcripts = sorted(recordings_dir.rglob("transcripts/*.txt"))
    notes = sorted(recordings_dir.rglob("notes/*.md"))
    all_files = transcripts + notes

    if not all_files:
        print("No transcripts or notes found.")
        sys.exit(0)

    # Test Ollama connection
    try:
        get_embedding("test")
    except Exception as e:
        print(f"Cannot connect to Ollama at {OLLAMA_URL}: {e}")
        print("Start Ollama with: brew services start ollama")
        sys.exit(1)

    # Determine which files need embedding
    old_manifest = {} if full_rebuild else _load_manifest()
    new_manifest: dict[str, float] = {}
    files_to_embed: list[Path] = []

    for f in all_files:
        rel = str(f.relative_to(recordings_dir))
        mtime = f.stat().st_mtime
        new_manifest[rel] = mtime

        if full_rebuild or rel not in old_manifest or old_manifest[rel] != mtime:
            files_to_embed.append(f)

    if not files_to_embed and not full_rebuild:
        print(f"All {len(all_files)} files already up-to-date. Nothing to embed.")
        print("Use --full to force a full rebuild.")
        sys.exit(0)

    mode = "full rebuild" if full_rebuild else "incremental"
    print(f"Found {len(all_files)} total files, {len(files_to_embed)} to embed ({mode}).")

    # For incremental: load existing records we want to keep
    existing_records = []
    if not full_rebuild and DB_PATH.exists():
        try:
            db = lancedb.connect(str(DB_PATH))
            table = db.open_table("recordings")
            all_existing = table.to_pandas()

            # Keep records whose source file is NOT being re-embedded
            re_embed_sources = {str(f.relative_to(recordings_dir)) for f in files_to_embed}
            keep_mask = ~all_existing["source"].isin(re_embed_sources)
            kept = all_existing[keep_mask]

            # Only keep chunk-level records (drop old summaries — they'll be regenerated)
            if "level" in all_existing.columns:
                keep_mask = keep_mask & (all_existing["level"] == LEVEL_CHUNK)
            kept = all_existing[keep_mask]

            for _, row in kept.iterrows():
                ci = int(row["chunk_index"])
                existing_records.append({
                    "text": row["text"],
                    "vector": row["vector"].tolist() if hasattr(row["vector"], "tolist") else list(row["vector"]),
                    "source": row["source"],
                    "project": row["project"],
                    "source_type": row["source_type"],
                    "chunk_index": ci,
                    "level": row.get("level", LEVEL_CHUNK),
                    "section_index": int(row["section_index"]) if "section_index" in row.index and row.get("section_index") is not None else ci // SECTION_SIZE,
                    "created_date": row.get("created_date", None),
                })
            print(f"  Keeping {len(existing_records)} existing chunks.")
        except Exception:
            existing_records = []

    # Embed new/modified files
    new_records = []
    for source_file in files_to_embed:
        source_type = "transcript" if "transcripts" in source_file.parts else "notes"
        project = source_file.parent.parent.relative_to(recordings_dir)
        text = source_file.read_text().strip()
        if not text:
            continue

        # Resolve original file for date extraction
        original = _find_original_file(source_file)
        created_date = extract_date(original) if original else None

        chunks = chunk_text(text)
        print(f"  {source_file.relative_to(recordings_dir)} → {len(chunks)} chunks", end="", flush=True)

        vectors = _embed_chunks(chunks)
        skipped = sum(1 for v in vectors if v is None)
        if skipped:
            print(f" ✓ ({skipped} chunk{'s' if skipped != 1 else ''} failed)")
        else:
            print(" ✓")

        for i, (chunk, vector) in enumerate(zip(chunks, vectors)):
            if vector is None:
                continue  # skip chunks that failed to embed
            new_records.append({
                "text": chunk,
                "vector": vector,
                "source": str(source_file.relative_to(recordings_dir)),
                "project": str(project),
                "source_type": source_type,
                "chunk_index": i,
                "level": LEVEL_CHUNK,
                "section_index": i // SECTION_SIZE,
                "created_date": created_date,
            })

    all_records = existing_records + new_records
    if not all_records:
        print("No content to embed.")
        sys.exit(0)

    print(f"\nStoring {len(all_records)} total chunks ({len(new_records)} new) in {DB_PATH}")
    db = lancedb.connect(str(DB_PATH))
    table = db.create_table("recordings", all_records, mode="overwrite")

    # Create vector index with cosine metric for semantic search
    try:
        table.create_index(metric="cosine", replace=True)
        print("  Vector index (cosine) created.")
    except Exception as e:
        print(f"  Vector index creation skipped: {e}")

    # Create FTS index for hybrid search
    create_fts_index(DB_PATH)

    # Remove stale files from manifest
    current_files = {str(f.relative_to(recordings_dir)) for f in all_files}
    new_manifest = {k: v for k, v in new_manifest.items() if k in current_files}
    _save_manifest(new_manifest)

    print("Done.")


if __name__ == "__main__":
    main()
