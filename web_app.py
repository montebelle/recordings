#!/usr/bin/env python3
"""Local web app for recordings search and pipeline management."""

import asyncio
import json
from pathlib import Path

import requests

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

try:
    from .search_core import (
        DEFAULT_TOP_K, CHAT_MODEL, answer_query, answer_query_stream,
        ollama_models, summarize_conversation, ContextOverflowError,
    )
    from .pipeline import (
        scan_files, run_transcribe, run_extract, run_notes,
        run_embed, run_summarize, run_full_pipeline, _pipeline_running,
        ALL_EXTENSIONS,
    )
    from . import sessions_db
except ImportError:
    from search_core import (
        DEFAULT_TOP_K, CHAT_MODEL, answer_query, answer_query_stream,
        ollama_models, summarize_conversation, ContextOverflowError,
    )
    from pipeline import (
        scan_files, run_transcribe, run_extract, run_notes,
        run_embed, run_summarize, run_full_pipeline, _pipeline_running,
        ALL_EXTENSIONS,
    )
    import sessions_db

APP_DIR = Path(__file__).parent
STATIC_DIR = APP_DIR / "web"
MAX_UPLOAD_BYTES = 500_000_000  # 500 MB

app = FastAPI(title="Recordings Search")
# Local-only service: allow only loopback origins. Override with $RECORDINGS_CORS_ORIGINS
# (comma-separated) if you need to access the UI from another host.
import os
_cors_env = os.environ.get("RECORDINGS_CORS_ORIGINS", "")
if _cors_env.strip():
    _allowed_origins = [o.strip() for o in _cors_env.split(",") if o.strip()]
else:
    _allowed_origins = [
        "http://localhost:8001",
        "http://127.0.0.1:8001",
    ]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------- Request schemas ----------

class ChatMessage(BaseModel):
    role: str = Field(pattern="^(user|assistant)$")
    content: str


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=DEFAULT_TOP_K, ge=1, le=20)
    history: list[ChatMessage] = Field(default_factory=list)
    temperature: float = Field(default=0.3, ge=0.0, le=2.0)
    model: str | None = Field(default=None)
    think: bool | None = Field(default=None)
    summary: str | None = Field(default=None)


class CompactRequest(BaseModel):
    history: list[ChatMessage] = Field(min_length=2)
    model: str | None = Field(default=None)


class SessionCreate(BaseModel):
    title: str = Field(default="New Chat", max_length=200)
    model: str | None = None
    temperature: float = Field(default=0.3, ge=0.0, le=2.0)
    top_k: int = Field(default=7, ge=1, le=20)
    think: bool = False


class SessionUpdate(BaseModel):
    title: str | None = Field(default=None, max_length=200)
    model: str | None = None
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    top_k: int | None = Field(default=None, ge=1, le=20)
    think: bool | None = None
    summary: str | None = None
    tokens: int | None = None


class MessageCreate(BaseModel):
    role: str = Field(pattern="^(user|assistant)$")
    content: str


class CompactSession(BaseModel):
    summary: str
    messages: list[ChatMessage]
    tokens: int = 0


class PipelineRequest(BaseModel):
    full_rebuild: bool = False


# ---------- Static / search ----------

@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.post("/api/search")
def search(payload: SearchRequest):
    query = payload.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Query cannot be empty.")
    try:
        return answer_query(query, top_k=payload.top_k)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Search failed: {exc}") from exc


@app.post("/api/search/stream")
async def search_stream(payload: SearchRequest):
    """SSE endpoint that streams the answer token-by-token."""
    query = payload.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    def event_generator():
        try:
            history = [m.model_dump() for m in payload.history]
            for msg in answer_query_stream(
                query,
                top_k=payload.top_k,
                history=history,
                temperature=payload.temperature,
                model=payload.model,
                think=payload.think,
                summary=payload.summary,
            ):
                yield {"data": json.dumps(msg)}
        except ContextOverflowError as exc:
            yield {"data": json.dumps({"type": "error", "detail": str(exc), "code": "context_overflow"})}
        except FileNotFoundError as exc:
            yield {"data": json.dumps({"type": "error", "detail": str(exc)})}
        except (TimeoutError, requests.exceptions.Timeout) as exc:
            yield {"data": json.dumps({"type": "error", "detail": f"Ollama timed out — is the model loaded? Try again. ({exc})"})}
        except requests.exceptions.ConnectionError as exc:
            yield {"data": json.dumps({"type": "error", "detail": f"Cannot connect to Ollama at localhost:11434. Is it running? ({exc})"})}
        except Exception as exc:
            yield {"data": json.dumps({"type": "error", "detail": f"Search failed: {exc}"})}

    return EventSourceResponse(event_generator())


# ---------- Models ----------

@app.get("/api/models")
def list_models():
    """Return available Ollama chat models with context window sizes."""
    return {"models": ollama_models(), "default": CHAT_MODEL}


# ---------- Context compaction ----------

@app.post("/api/compact")
def compact(payload: CompactRequest):
    """Summarize conversation history for context compaction."""
    history = [m.model_dump() for m in payload.history]
    try:
        summary = summarize_conversation(history, model=payload.model)
        return {"summary": summary}
    except Exception as exc:
        raise HTTPException(500, f"Compaction failed: {exc}") from exc


# ---------- File management ----------

@app.get("/api/files")
def list_files():
    """Return all source files with pipeline status."""
    return {"files": scan_files(APP_DIR)}


@app.post("/api/upload")
async def upload_file(
    file: UploadFile = File(...),
    project: str = Form(...),
):
    """Upload a file to a project folder."""
    # Validate extension
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALL_EXTENSIONS:
        allowed = ", ".join(sorted(ALL_EXTENSIONS))
        raise HTTPException(400, f"Unsupported file type '{suffix}'. Allowed: {allowed}")

    # Validate project path (no traversal)
    project = project.strip().strip("/")
    if not project or ".." in project:
        raise HTTPException(400, "Invalid project path.")

    dest_dir = APP_DIR / project
    dest_dir.mkdir(parents=True, exist_ok=True)

    # Check resolved path stays inside recordings dir
    if not dest_dir.resolve().is_relative_to(APP_DIR.resolve()):
        raise HTTPException(400, "Invalid project path.")

    dest = dest_dir / file.filename
    size = 0
    with open(dest, "wb") as f:
        while chunk := await file.read(1024 * 1024):
            size += len(chunk)
            if size > MAX_UPLOAD_BYTES:
                f.close()
                dest.unlink(missing_ok=True)
                raise HTTPException(413, "File too large (500 MB max).")
            f.write(chunk)

    return {"status": "ok", "path": str(dest.relative_to(APP_DIR)), "size": size}


# ---------- Pipeline ----------

PIPELINE_STEPS = {
    "transcribe": lambda d, cb: run_transcribe(d, cb),
    "extract": lambda d, cb: run_extract(d, cb),
    "notes": lambda d, cb: run_notes(d, cb),
    "embed": lambda d, cb, **kw: run_embed(d, progress_cb=cb, **kw),
    "summarize": lambda d, cb, **kw: run_summarize(d, progress_cb=cb, **kw),
    "all": lambda d, cb: run_full_pipeline(d, cb),
}


@app.post("/api/pipeline/{step}")
async def pipeline(step: str, payload: PipelineRequest = PipelineRequest()):
    """SSE endpoint for pipeline execution."""
    if step not in PIPELINE_STEPS:
        raise HTTPException(400, f"Unknown step '{step}'. Use: {', '.join(PIPELINE_STEPS)}")

    if not _pipeline_running.acquire(blocking=False):
        raise HTTPException(409, "A pipeline is already running. Wait for it to finish.")

    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue()

    def progress_cb(msg: dict):
        asyncio.run_coroutine_threadsafe(queue.put(msg), loop)

    def execute():
        try:
            if step == "embed":
                run_embed(APP_DIR, full_rebuild=payload.full_rebuild, progress_cb=progress_cb)
            elif step == "summarize":
                run_summarize(APP_DIR, full_rebuild=payload.full_rebuild, progress_cb=progress_cb)
            elif step == "all":
                run_full_pipeline(APP_DIR, progress_cb=progress_cb)
            else:
                PIPELINE_STEPS[step](APP_DIR, progress_cb)
            asyncio.run_coroutine_threadsafe(
                queue.put({"type": "done"}), loop,
            )
        except Exception as e:
            asyncio.run_coroutine_threadsafe(
                queue.put({"type": "error", "detail": str(e)}), loop,
            )
        finally:
            _pipeline_running.release()

    loop.run_in_executor(None, execute)

    async def event_generator():
        while True:
            try:
                msg = await asyncio.wait_for(queue.get(), timeout=15)
                yield {"data": json.dumps(msg)}
                if msg.get("type") in ("done", "error"):
                    break
            except asyncio.TimeoutError:
                # Send keepalive ping to prevent connection drop
                yield {"data": json.dumps({"type": "ping"})}

    return EventSourceResponse(event_generator(), ping=20)


# ---------- Sessions ----------

@app.post("/api/sessions")
def session_create(payload: SessionCreate):
    session = sessions_db.create_session(
        title=payload.title,
        model=payload.model,
        temperature=payload.temperature,
        top_k=payload.top_k,
        think=payload.think,
    )
    return {"session": session}


@app.get("/api/sessions")
def session_list(limit: int = 50, offset: int = 0):
    return {"sessions": sessions_db.list_sessions(limit=limit, offset=offset)}


@app.get("/api/sessions/{session_id}")
def session_get(session_id: str):
    session = sessions_db.get_session(session_id)
    if not session:
        raise HTTPException(404, "Session not found")
    messages = sessions_db.get_messages(session_id)
    return {"session": session, "messages": messages}


@app.patch("/api/sessions/{session_id}")
def session_update(session_id: str, payload: SessionUpdate):
    fields = payload.model_dump(exclude_none=True)
    if not fields:
        raise HTTPException(400, "No fields to update")
    session = sessions_db.update_session(session_id, **fields)
    if not session:
        raise HTTPException(404, "Session not found")
    return {"session": session}


@app.delete("/api/sessions/{session_id}")
def session_delete(session_id: str):
    if not sessions_db.delete_session(session_id):
        raise HTTPException(404, "Session not found")
    return {"status": "ok"}


@app.post("/api/sessions/{session_id}/messages")
def session_add_message(session_id: str, payload: MessageCreate):
    session = sessions_db.get_session(session_id)
    if not session:
        raise HTTPException(404, "Session not found")
    message = sessions_db.add_message(session_id, payload.role, payload.content)
    return {"message": message}


@app.post("/api/sessions/{session_id}/compact")
def session_compact(session_id: str, payload: CompactSession):
    """Replace session messages after compaction."""
    session = sessions_db.get_session(session_id)
    if not session:
        raise HTTPException(404, "Session not found")
    sessions_db.replace_messages_after_compact(
        session_id,
        messages=[m.model_dump() for m in payload.messages],
        summary=payload.summary,
        tokens=payload.tokens,
    )
    return {"status": "ok"}


# ---------- Static files (must be last) ----------

app.mount("/web", StaticFiles(directory=STATIC_DIR), name="web")
