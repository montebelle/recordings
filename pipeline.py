#!/usr/bin/env python3
"""Pipeline orchestration for recordings: transcribe, extract, notes, embed.

All long-running functions accept a ``progress_cb(dict)`` callback so
callers (the web UI) can stream progress via SSE.
"""

from __future__ import annotations

import gc
import json
import re as _re
import threading
from collections.abc import Callable
from pathlib import Path

import requests

# ---------------------------------------------------------------------------
# Locks
# ---------------------------------------------------------------------------
gpu_lock = threading.Lock()          # serialize Apple-Silicon GPU work
_pipeline_running = threading.Lock()  # prevent concurrent pipeline runs

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
RECORDINGS_DIR = Path(__file__).parent
WHISPER_MODEL = "mlx-community/whisper-large-v3-turbo"

AUDIO_EXTENSIONS = {".m4a"}
DOC_EXTENSIONS = {".pdf", ".docx", ".xlsx", ".xls", ".pptx", ".eml", ".msg", ".txt"}
ALL_EXTENSIONS = AUDIO_EXTENSIONS | DOC_EXTENSIONS

_noop: Callable[[dict], None] = lambda d: None

OLLAMA_BASE = "http://localhost:11434"


def _unload_ollama_models() -> None:
    """Tell Ollama to unload all loaded models to free GPU memory."""
    try:
        resp = requests.get(f"{OLLAMA_BASE}/api/ps", timeout=5)
        if resp.status_code != 200:
            return
        for model in resp.json().get("models", []):
            name = model.get("name")
            if name:
                requests.post(
                    f"{OLLAMA_BASE}/api/generate",
                    json={"model": name, "keep_alive": 0},
                    timeout=10,
                )
    except Exception:
        pass  # Ollama not running — nothing to unload


# ---------------------------------------------------------------------------
# Text extraction helpers (PDF, DOCX, XLSX, PPTX)
# ---------------------------------------------------------------------------

def extract_text(path: Path) -> str | None:
    """Extract plain text from a document.  Returns None on failure."""
    ext = path.suffix.lower()
    try:
        if ext == ".txt":
            content = path.read_text().strip()
            return content if content else None
        if ext == ".pdf":
            return _read_pdf(path)
        if ext == ".docx":
            return _read_docx(path)
        if ext in (".xlsx", ".xls"):
            return _read_xlsx(path)
        if ext == ".pptx":
            return _read_pptx(path)
        if ext == ".eml":
            return _read_eml(path)
        if ext == ".msg":
            return _read_msg(path)
    except Exception:
        return None
    return None


def _read_pdf(path: Path) -> str | None:
    import pymupdf
    doc = pymupdf.open(str(path))
    pages = [p.get_text().strip() for p in doc if p.get_text().strip()]
    doc.close()
    content = "\n\n".join(pages)
    return content if content.strip() else None


def _read_docx(path: Path) -> str | None:
    from docx import Document
    doc = Document(str(path))
    paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
    content = "\n\n".join(paragraphs)
    return content if content.strip() else None


def _read_xlsx(path: Path) -> str | None:
    from openpyxl import load_workbook
    wb = load_workbook(str(path), read_only=True, data_only=True)
    parts = []
    for name in wb.sheetnames:
        ws = wb[name]
        rows = []
        for row in ws.iter_rows(values_only=True):
            cells = [str(c) if c is not None else "" for c in row]
            if any(cells):
                rows.append("\t".join(cells))
        if rows:
            parts.append(f"--- Sheet: {name} ---\n" + "\n".join(rows))
    wb.close()
    content = "\n\n".join(parts)
    return content if content.strip() else None


def _read_pptx(path: Path) -> str | None:
    from pptx import Presentation
    prs = Presentation(str(path))
    slides = []
    for i, slide in enumerate(prs.slides, 1):
        texts = []
        for shape in slide.shapes:
            if shape.has_text_frame:
                for para in shape.text_frame.paragraphs:
                    text = para.text.strip()
                    if text:
                        texts.append(text)
        if texts:
            slides.append(f"--- Slide {i} ---\n" + "\n".join(texts))
    content = "\n\n".join(slides)
    return content if content.strip() else None


def _read_eml(path: Path) -> str | None:
    import email
    from email import policy
    raw = path.read_bytes()
    msg = email.message_from_bytes(raw, policy=policy.default)
    parts = []
    # Header block
    subj = msg.get("Subject", "")
    frm = msg.get("From", "")
    to = msg.get("To", "")
    date = msg.get("Date", "")
    if subj:
        parts.append(f"Subject: {subj}")
    if frm:
        parts.append(f"From: {frm}")
    if to:
        parts.append(f"To: {to}")
    if date:
        parts.append(f"Date: {date}")
    # Body
    body = msg.get_body(preferencelist=("plain", "html"))
    if body:
        text = body.get_content()
        if body.get_content_type() == "text/html":
            # Strip HTML tags for plain text
            import re
            text = re.sub(r"<[^>]+>", " ", text)
            text = re.sub(r"\s+", " ", text).strip()
        if text.strip():
            parts.append(f"\n{text.strip()}")
    content = "\n".join(parts)
    return content if content.strip() else None


def _read_msg(path: Path) -> str | None:
    import extract_msg
    msg = extract_msg.Message(str(path))
    parts = []
    if msg.subject:
        parts.append(f"Subject: {msg.subject}")
    if msg.sender:
        parts.append(f"From: {msg.sender}")
    if msg.to:
        parts.append(f"To: {msg.to}")
    if msg.date:
        parts.append(f"Date: {msg.date}")
    if msg.body and msg.body.strip():
        parts.append(f"\n{msg.body.strip()}")
    msg.close()
    content = "\n".join(parts)
    return content if content.strip() else None


# ---------------------------------------------------------------------------
# Date metadata extraction
# ---------------------------------------------------------------------------

# PDF creation date format: D:YYYYMMDDHHmmSS+HH'mm' (or variants)
_PDF_DATE_RE = _re.compile(r"D:(\d{4})(\d{2})(\d{2})")


def _fmt_date(dt) -> str | None:
    """Format a datetime-like object to YYYY-MM-DD, or None."""
    if dt is None:
        return None
    try:
        return dt.strftime("%Y-%m-%d")
    except Exception:
        return None


def extract_date(path: Path) -> str | None:
    """Extract the internal creation date from a document's metadata.

    Returns an ISO date string 'YYYY-MM-DD' or None if unavailable.
    Uses internal document metadata only — never filesystem mtime.
    """
    ext = path.suffix.lower()
    try:
        if ext == ".pdf":
            return _date_from_pdf(path)
        if ext == ".docx":
            return _date_from_docx(path)
        if ext in (".xlsx", ".xls"):
            return _date_from_xlsx(path)
        if ext == ".pptx":
            return _date_from_pptx(path)
        if ext == ".eml":
            return _date_from_eml(path)
        if ext == ".msg":
            return _date_from_msg(path)
    except Exception:
        return None
    return None  # .m4a and unknown types


def _date_from_pdf(path: Path) -> str | None:
    import pymupdf
    doc = pymupdf.open(str(path))
    raw = doc.metadata.get("creationDate", "")
    doc.close()
    if not raw:
        return None
    m = _PDF_DATE_RE.match(raw)
    return f"{m.group(1)}-{m.group(2)}-{m.group(3)}" if m else None


def _date_from_docx(path: Path) -> str | None:
    from docx import Document
    doc = Document(str(path))
    return _fmt_date(doc.core_properties.created)


def _date_from_xlsx(path: Path) -> str | None:
    from openpyxl import load_workbook
    wb = load_workbook(str(path), read_only=True)
    dt = wb.properties.created
    wb.close()
    return _fmt_date(dt)


def _date_from_pptx(path: Path) -> str | None:
    from pptx import Presentation
    prs = Presentation(str(path))
    return _fmt_date(prs.core_properties.created)


def _date_from_eml(path: Path) -> str | None:
    import email
    from email import policy
    from email.utils import parsedate_to_datetime
    raw = path.read_bytes()
    msg = email.message_from_bytes(raw, policy=policy.default)
    date_str = msg.get("Date")
    if not date_str:
        return None
    return _fmt_date(parsedate_to_datetime(date_str))


def _date_from_msg(path: Path) -> str | None:
    import extract_msg
    msg = extract_msg.Message(str(path))
    dt = msg.date
    msg.close()
    return _fmt_date(dt)


def _find_original_file(transcript_path: Path) -> Path | None:
    """Given a transcript at <dir>/transcripts/<stem>.txt, find the original source file."""
    if "transcripts" not in transcript_path.parts:
        return None
    parent_dir = transcript_path.parent.parent
    stem = transcript_path.stem
    for ext in ALL_EXTENSIONS:
        candidate = parent_dir / f"{stem}{ext}"
        if candidate.exists():
            return candidate
    return None


# ---------------------------------------------------------------------------
# File scanning
# ---------------------------------------------------------------------------

def scan_files(recordings_dir: Path | None = None) -> list[dict]:
    """Return every source file with its pipeline status."""
    recordings_dir = recordings_dir or RECORDINGS_DIR

    # Build set of embedded source paths for "is_embedded" check.
    # First try the manifest; fall back to querying LanceDB directly.
    embedded_sources: set[str] = set()

    manifest_path = recordings_dir / "vectordb" / "manifest.json"
    if manifest_path.exists():
        try:
            embedded_sources = set(json.loads(manifest_path.read_text()))
        except Exception:
            pass

    if not embedded_sources:
        # No manifest — check vector DB directly
        db_path = recordings_dir / "vectordb"
        if db_path.exists():
            try:
                import lancedb
                db = lancedb.connect(str(db_path))
                table = db.open_table("recordings")
                df = table.to_pandas()
                embedded_sources = set(df["source"].unique())
            except Exception:
                pass

    files: list[dict] = []

    for ext in sorted(ALL_EXTENSIONS):
        for path in sorted(recordings_dir.rglob(f"*{ext}")):
            # Skip files inside transcripts/notes/vectordb dirs
            if any(p in ("transcripts", "notes", "vectordb", "__pycache__") for p in path.parts):
                continue

            rel = path.relative_to(recordings_dir)
            project = str(rel.parent) if str(rel.parent) != "." else ""
            stem = path.stem
            is_audio = ext in AUDIO_EXTENSIONS

            # Transcript/extract check: <project>/transcripts/<stem>.txt
            transcript_dir = path.parent / "transcripts"
            transcript_path = transcript_dir / f"{stem}.txt"
            has_text = transcript_path.exists()

            # Split into transcribed (audio) vs extracted (docs)
            has_transcribed = has_text if is_audio else None
            has_extracted = has_text if not is_audio else None

            # Notes check: <project>/notes/<stem>.docx (audio only)
            notes_dir = path.parent / "notes"
            notes_path = notes_dir / f"{stem}.docx"
            has_notes = notes_path.exists() if is_audio else None

            # Embedded check: transcript rel path in embedded sources
            transcript_rel = str(transcript_path.relative_to(recordings_dir)) if has_text else ""
            is_embedded = transcript_rel in embedded_sources if has_text else False

            files.append({
                "project": project,
                "name": path.name,
                "file_type": "audio" if is_audio else ext.lstrip("."),
                "has_transcribed": has_transcribed,
                "has_extracted": has_extracted,
                "has_notes": has_notes,
                "is_embedded": is_embedded,
            })

    return files


# ---------------------------------------------------------------------------
# Pipeline steps
# ---------------------------------------------------------------------------

def run_transcribe(
    recordings_dir: Path | None = None,
    progress_cb: Callable[[dict], None] = _noop,
) -> None:
    """Transcribe pending .m4a files with MLX Whisper."""
    recordings_dir = recordings_dir or RECORDINGS_DIR

    # Find audio files missing transcripts
    pending = []
    for path in sorted(recordings_dir.rglob("*.m4a")):
        if any(p in ("transcripts", "notes", "vectordb") for p in path.parts):
            continue
        transcript = path.parent / "transcripts" / f"{path.stem}.txt"
        if not transcript.exists():
            pending.append(path)

    if not pending:
        progress_cb({"step": "transcribe", "status": "skipped"})
        return

    _unload_ollama_models()
    progress_cb({"step": "transcribe", "status": "loading_model"})

    import mlx_whisper

    with gpu_lock:
        total = len(pending)
        for i, audio_path in enumerate(pending, 1):
            rel = str(audio_path.relative_to(recordings_dir))
            progress_cb({
                "step": "transcribe", "status": "processing",
                "file": rel, "current": i, "total": total,
            })

            result = mlx_whisper.transcribe(
                str(audio_path),
                path_or_hf_repo=WHISPER_MODEL,
                verbose=False,
            )

            transcript_dir = audio_path.parent / "transcripts"
            transcript_dir.mkdir(exist_ok=True)
            (transcript_dir / f"{audio_path.stem}.txt").write_text(result["text"])

            progress_cb({
                "step": "transcribe", "status": "completed",
                "file": rel, "current": i, "total": total,
            })

    progress_cb({"step": "transcribe", "status": "done", "processed": len(pending)})


def run_extract(
    recordings_dir: Path | None = None,
    progress_cb: Callable[[dict], None] = _noop,
) -> None:
    """Extract text from pending document files (PDF, DOCX, XLSX, PPTX)."""
    recordings_dir = recordings_dir or RECORDINGS_DIR

    pending = []
    for ext in sorted(DOC_EXTENSIONS):
        for path in sorted(recordings_dir.rglob(f"*{ext}")):
            if any(p in ("transcripts", "notes", "vectordb", "__pycache__") for p in path.parts):
                continue
            transcript = path.parent / "transcripts" / f"{path.stem}.txt"
            if not transcript.exists():
                pending.append(path)

    if not pending:
        progress_cb({"step": "extract", "status": "skipped"})
        return

    total = len(pending)
    for i, doc_path in enumerate(pending, 1):
        rel = str(doc_path.relative_to(recordings_dir))
        progress_cb({
            "step": "extract", "status": "processing",
            "file": rel, "current": i, "total": total,
        })

        text = extract_text(doc_path)
        if text:
            transcript_dir = doc_path.parent / "transcripts"
            transcript_dir.mkdir(exist_ok=True)
            (transcript_dir / f"{doc_path.stem}.txt").write_text(text)

            progress_cb({
                "step": "extract", "status": "completed",
                "file": rel, "current": i, "total": total,
            })
        else:
            progress_cb({
                "step": "extract", "status": "failed",
                "file": rel, "current": i, "total": total,
            })

    progress_cb({"step": "extract", "status": "done", "processed": total})


def run_notes(
    recordings_dir: Path | None = None,
    progress_cb: Callable[[dict], None] = _noop,
) -> None:
    """Generate notes for audio transcripts that don't have notes yet."""
    recordings_dir = recordings_dir or RECORDINGS_DIR

    # Only generate notes for AUDIO transcripts (not extracted docs)
    pending = []
    for audio_path in sorted(recordings_dir.rglob("*.m4a")):
        if any(p in ("transcripts", "notes", "vectordb") for p in audio_path.parts):
            continue
        transcript = audio_path.parent / "transcripts" / f"{audio_path.stem}.txt"
        notes_file = audio_path.parent / "notes" / f"{audio_path.stem}.docx"
        if transcript.exists() and not notes_file.exists():
            pending.append((audio_path, transcript))

    if not pending:
        progress_cb({"step": "notes", "status": "skipped"})
        return

    _unload_ollama_models()
    progress_cb({"step": "notes", "status": "loading_model"})

    from mlx_lm import stream_generate, load
    try:
        from .notes import NOTES_MODEL, SYSTEM_PROMPT, MAX_TOKENS, clean_llm_output, markdown_to_docx
    except ImportError:
        from notes import NOTES_MODEL, SYSTEM_PROMPT, MAX_TOKENS, clean_llm_output, markdown_to_docx

    with gpu_lock:
        model, tokenizer = load(NOTES_MODEL)

        total = len(pending)
        for i, (audio_path, transcript_path) in enumerate(pending, 1):
            rel = str(transcript_path.relative_to(recordings_dir))
            progress_cb({
                "step": "notes", "status": "processing",
                "file": rel, "current": i, "total": total,
            })

            transcript_text = transcript_path.read_text()

            if hasattr(tokenizer, "apply_chat_template"):
                messages = [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": transcript_text},
                ]
                prompt = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True,
                )
            else:
                prompt = f"{SYSTEM_PROMPT}\n\nTRANSCRIPT:\n{transcript_text}\n\nDETAILED NOTES:"

            # Stream generation so we can emit periodic progress keepalives
            full_text = ""
            token_count = 0
            for resp in stream_generate(
                model, tokenizer, prompt=prompt, max_tokens=MAX_TOKENS,
            ):
                full_text += resp.text
                token_count = resp.generation_tokens
                # Emit progress every 50 tokens to keep SSE alive
                if token_count % 50 == 0:
                    progress_cb({
                        "step": "notes", "status": "generating",
                        "file": rel, "current": i, "total": total,
                        "tokens": token_count,
                    })

            cleaned = clean_llm_output(full_text)
            doc = markdown_to_docx(cleaned)

            notes_dir = audio_path.parent / "notes"
            notes_dir.mkdir(exist_ok=True)
            doc.save(str(notes_dir / f"{audio_path.stem}.docx"))

            progress_cb({
                "step": "notes", "status": "completed",
                "file": rel, "current": i, "total": total,
            })

        # Free GPU memory
        del model, tokenizer
        gc.collect()

    progress_cb({"step": "notes", "status": "done", "processed": len(pending)})


def run_embed(
    recordings_dir: Path | None = None,
    full_rebuild: bool = False,
    progress_cb: Callable[[dict], None] = _noop,
) -> None:
    """Embed all transcripts (audio + doc) into LanceDB."""
    recordings_dir = recordings_dir or RECORDINGS_DIR

    try:
        from .embed import (
            DB_PATH, MANIFEST_PATH,
            get_embedding, chunk_text,
            _load_manifest, _save_manifest, _embed_chunks,
            create_fts_index,
            LEVEL_CHUNK, LEVEL_SECTION, LEVEL_DOCUMENT, SECTION_SIZE,
        )
        from .search_core import invalidate_table_cache
    except ImportError:
        from embed import (
            DB_PATH, MANIFEST_PATH,
            get_embedding, chunk_text,
            _load_manifest, _save_manifest, _embed_chunks,
            create_fts_index,
            LEVEL_CHUNK, LEVEL_SECTION, LEVEL_DOCUMENT, SECTION_SIZE,
        )
        from search_core import invalidate_table_cache
    import lancedb

    progress_cb({"step": "embed", "status": "scanning"})

    # Collect all transcript files (both audio transcripts and doc extracts)
    transcripts = sorted(recordings_dir.rglob("transcripts/*.txt"))
    notes_md = sorted(recordings_dir.rglob("notes/*.md"))
    all_files = transcripts + notes_md

    if not all_files:
        progress_cb({"step": "embed", "status": "skipped"})
        return

    # Test Ollama
    try:
        get_embedding("test")
    except Exception as e:
        progress_cb({"step": "embed", "status": "error", "detail": f"Ollama unavailable: {e}"})
        return

    # Determine what needs embedding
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
        progress_cb({"step": "embed", "status": "skipped"})
        return

    # Load existing records to keep (incremental)
    existing_records = []
    if not full_rebuild and DB_PATH.exists():
        try:
            db = lancedb.connect(str(DB_PATH))
            table = db.open_table("recordings")
            all_existing = table.to_pandas()
            re_embed_sources = {str(f.relative_to(recordings_dir)) for f in files_to_embed}
            keep_mask = ~all_existing["source"].isin(re_embed_sources)
            # Only keep chunk-level records (drop old summaries — they'll be regenerated)
            if "level" in all_existing.columns:
                keep_mask = keep_mask & (all_existing["level"] == LEVEL_CHUNK)
            kept = all_existing[keep_mask]
            for _, row in kept.iterrows():
                ci = int(row["chunk_index"])
                existing_records.append({
                    "text": row["text"],
                    "vector": row["vector"].tolist() if hasattr(row["vector"], "tolist") else [float(x) for x in row["vector"]],
                    "source": row["source"],
                    "project": row["project"],
                    "source_type": row["source_type"],
                    "chunk_index": ci,
                    "level": row.get("level", LEVEL_CHUNK),
                    "section_index": int(row["section_index"]) if "section_index" in row.index and row.get("section_index") is not None else ci // SECTION_SIZE,
                    "created_date": row.get("created_date", None),
                })
        except Exception:
            existing_records = []

    # Embed new files
    new_records = []
    failed_files = []
    total = len(files_to_embed)
    for idx, source_file in enumerate(files_to_embed, 1):
        source_type = "transcript" if "transcripts" in source_file.parts else "notes"
        project = source_file.parent.parent.relative_to(recordings_dir)
        text = source_file.read_text().strip()
        if not text:
            continue

        # Resolve original file for date extraction
        original = _find_original_file(source_file)
        created_date = extract_date(original) if original else None

        rel = str(source_file.relative_to(recordings_dir))
        progress_cb({
            "step": "embed", "status": "processing",
            "file": rel, "current": idx, "total": total,
        })

        try:
            chunks = chunk_text(text)
            vectors = _embed_chunks(chunks)

            embedded = 0
            for i, (chunk, vector) in enumerate(zip(chunks, vectors)):
                if vector is None:
                    continue  # skip chunks that failed to embed
                new_records.append({
                    "text": chunk,
                    "vector": vector,
                    "source": rel,
                    "project": str(project),
                    "source_type": source_type,
                    "chunk_index": i,
                    "level": LEVEL_CHUNK,
                    "section_index": i // SECTION_SIZE,
                    "created_date": created_date,
                })
                embedded += 1

            progress_cb({
                "step": "embed", "status": "completed",
                "file": rel, "current": idx, "total": total,
                "chunks": embedded,
            })
        except Exception as e:
            failed_files.append(rel)
            progress_cb({
                "step": "embed", "status": "failed",
                "file": rel, "current": idx, "total": total,
                "detail": str(e),
            })

    all_records = existing_records + new_records
    # Filter out records with invalid vectors
    valid_records = []
    for r in all_records:
        v = r.get("vector")
        if v is None or not isinstance(v, (list, tuple)):
            print(f"  ⚠ Skipping record with bad vector type={type(v).__name__} source={r.get('source', '?')}")
            continue
        # Ensure all elements are float
        r["vector"] = [float(x) for x in v]
        valid_records.append(r)
    if valid_records:
        db = lancedb.connect(str(DB_PATH))
        db.create_table("recordings", valid_records, mode="overwrite")
        create_fts_index(DB_PATH)

    # Update manifest
    current_files = {str(f.relative_to(recordings_dir)) for f in all_files}
    new_manifest = {k: v for k, v in new_manifest.items() if k in current_files}
    _save_manifest(new_manifest)

    invalidate_table_cache()

    progress_cb({
        "step": "embed", "status": "done",
        "processed": len(files_to_embed),
        "total_chunks": len(all_records),
    })


def run_summarize(
    recordings_dir: Path | None = None,
    full_rebuild: bool = False,
    progress_cb: Callable[[dict], None] = _noop,
) -> None:
    """Generate hierarchical summaries (section + document) for all embedded sources."""
    recordings_dir = recordings_dir or RECORDINGS_DIR
    try:
        from .summarize import run_summarize as _run_summarize
    except ImportError:
        from summarize import run_summarize as _run_summarize
    _run_summarize(
        recordings_dir=recordings_dir,
        full_rebuild=full_rebuild,
        progress_cb=progress_cb,
    )


def run_full_pipeline(
    recordings_dir: Path | None = None,
    progress_cb: Callable[[dict], None] = _noop,
) -> None:
    """Run the complete pipeline: transcribe → extract → notes → embed → summarize."""
    recordings_dir = recordings_dir or RECORDINGS_DIR
    run_transcribe(recordings_dir, progress_cb)
    run_extract(recordings_dir, progress_cb)
    run_notes(recordings_dir, progress_cb)
    run_embed(recordings_dir, full_rebuild=False, progress_cb=progress_cb)
    _unload_ollama_models()
    run_summarize(recordings_dir, full_rebuild=False, progress_cb=progress_cb)


if __name__ == "__main__":
    import sys

    def _print_progress(d: dict) -> None:
        msg = d.get("message") or d.get("step") or ""
        if msg:
            print(msg, flush=True)

    full = "--full" in sys.argv
    if full:
        rdir = RECORDINGS_DIR
        run_transcribe(rdir, _print_progress)
        run_extract(rdir, _print_progress)
        run_notes(rdir, _print_progress)
        run_embed(rdir, full_rebuild=True, progress_cb=_print_progress)
        _unload_ollama_models()
        run_summarize(rdir, full_rebuild=True, progress_cb=_print_progress)
    else:
        run_full_pipeline(progress_cb=_print_progress)
