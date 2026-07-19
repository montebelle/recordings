# Recordings

**Fully local RAG pipeline for meeting recordings, documents, and email.** Transcribes, indexes, and makes everything searchable — with a web UI and an MCP server so an assistant can query it directly. All processing runs on-device.

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-%E2%89%A53.10-blue)](https://www.python.org/)
[![Local only](https://img.shields.io/badge/data-100%25%20local-success)](#what-this-does)
[![Vector store](https://img.shields.io/badge/vectors-LanceDB-orange)](https://lancedb.com/)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m uvicorn web_app:app --port 8001    # then open http://127.0.0.1:8001
```

## Contents

- [What This Does](#what-this-does)
- [TL;DR - Just Get Started](#tldr---just-get-started)
- [Installation](#installation)
- [Quick Start (Web UI)](#quick-start-web-ui)
- [Common Workflows](#common-workflows)
- [Quick Start (CLI)](#quick-start-cli)
- [Structure](#structure)
- [Quick Start](#quick-start)
- [Pipeline](#pipeline)
- [Web UI](#web-ui)
- [Sessions](#sessions)
- [API Endpoints](#api-endpoints)
- [CLI Usage](#cli-usage)
- [MCP Server](#mcp-server)
- [SharePoint Files](#sharepoint-files)
- [Privacy](#privacy)
- [Requirements](#requirements)
- [Troubleshooting](#troubleshooting)
- [License](#license)

## What This Does

**Upload files → Get a searchable AI assistant**

- Drop in meeting recordings (.m4a), documents (PDF, DOCX, XLSX), or emails (.eml, .msg)
- Automatically transcribes audio, extracts text, and generates structured notes
- Creates a searchable knowledge base with semantic search
- Ask questions in natural language and get AI-generated answers citing sources
- **100% local** - no data sent to external APIs, no cloud services

**Example**: Upload 50 meeting recordings → Ask "What decisions were made about the Q4 roadmap?" → Get an answer with exact meeting timestamps

---

## TL;DR - Just Get Started

```bash
# 1. Create and activate a Python virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. Install Ollama and pull models
ollama pull nomic-embed-text
ollama pull qwen3:14b

# 3. Install Python packages
pip install fastapi uvicorn sse-starlette lancedb requests pymupdf python-docx openpyxl python-pptx extract-msg

# 4. Start the web app
python -m uvicorn web_app:app --reload --port 8001

# 5. Open http://127.0.0.1:8001 and upload files in the Pipeline tab
```

---

## Installation

### Prerequisites

1. **Create and activate a Python virtual environment**:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

   The scripts use `#!/usr/bin/env python3` shebangs, so they pick up the active venv automatically. To exit the venv later: `deactivate`.

   **Note on runtime state.** Vector DB, chat session DB, and per-project audio/transcript folders are written next to the source files by default. Override with `RECORDINGS_STATE_DIR=/path/to/state-dir` to keep them outside the repo (recommended — see `.gitignore`).

   **CORS / network access.** The web app accepts requests only from `http://localhost:8001` and `http://127.0.0.1:8001` by default. Set `RECORDINGS_CORS_ORIGINS=https://your.host` (comma-separated) if you need to reach the UI from another origin.

2. **Install Ollama**: Download from [ollama.ai](https://ollama.ai)
   - **macOS**: Opens automatically after install
   - **Windows**: Installs as a service, runs in background

3. **Pull required models**:
   ```bash
   ollama pull nomic-embed-text
   ollama pull qwen3:14b
   ```

4. **Install Python dependencies**:
   ```bash
   pip install fastapi uvicorn sse-starlette lancedb requests pymupdf python-docx openpyxl python-pptx extract-msg
   ```

   **macOS with Apple Silicon (M1/M2/M3)** - for audio transcription:
   ```bash
   pip install mlx-whisper mlx-lm
   ```

   **Windows/Intel Mac** - audio transcription not supported (MLX requires Apple Silicon)

   **Note for Windows**: If you get "command not found" errors, use `python -m` prefix:
   ```bash
   python -m uvicorn ...
   python pipeline.py
   ```

### First-Time Setup

**Option A: Web UI (Recommended)**

1. Start the web app:
   ```bash
   uvicorn web_app:app --reload --port 8001
   ```

2. Open http://127.0.0.1:8001

3. Go to **Pipeline** tab → Upload files or drop them into folders

4. Click **Run All** to process everything

5. Go to **Search** tab → Start asking questions

**Option B: CLI**

1. Create project folders and add files:
   ```
   Recordings/
   ├── MyProject1/
   │   ├── recording.m4a
   │   └── document.pdf
   └── MyProject2/
       └── meeting.m4a
   ```

2. Run the full pipeline:
   ```bash
   python pipeline.py
   ```

3. Search:
   ```bash
   python search.py "your question here"
   ```

## Quick Start (Web UI)

```bash
# Check Ollama is running (should already be running on Windows/macOS)
ollama list

# Start the web app
uvicorn web_app:app --reload --port 8001

# Open http://127.0.0.1:8001
```

Use the **Pipeline tab** to upload files and run processing, or the **Search tab** to query your archive.

## Common Workflows

### Adding New Files

**Web UI**: Pipeline tab → Drag and drop → Click **Run All**

**CLI**:
```bash
# Drop files in any project folder, then:
python embed.py  # Only processes new/changed files
```

### Searching Your Archive

**Web UI**: Search tab → Type your question → Get streaming AI answer with sources

**CLI**:
```bash
python search.py "what was decided about the pricing model?"
```

### Rebuilding Everything

```bash
# If search quality degrades or you change chunking settings:
python embed.py --full
python summarize.py --full
```

## Quick Start (CLI)

```bash
# 1. Process your files (one-time setup)
./Recordings/pipeline.py  # Runs transcribe → extract → notes → embed → summarize

# 2. Search from command line
./Recordings/search.py "what was discussed about the Q4 roadmap?"

# 3. Add new files later
# Just drop them in a project folder and run:
./Recordings/embed.py     # Incremental - only processes new/changed files
```

## Structure

```
Recordings/
├── transcribe.py          # Audio (.m4a) → transcript via MLX Whisper
├── notes.py               # Transcript → structured .docx notes via MLX LM
├── embed.py               # Sentence-aware chunking + embedding into LanceDB
├── summarize.py           # Section + document summaries for hierarchical retrieval
├── search.py              # CLI semantic search + RAG answer generation
├── search_core.py         # Hybrid retrieval, RRF, context expansion, streaming
├── pipeline.py            # Pipeline orchestration (transcribe → extract → notes → embed → summarize)
├── web_app.py             # FastAPI app with SSE streaming search + pipeline management
├── sessions_db.py         # SQLite persistence for chat sessions and messages
├── web/                   # Static frontend (HTML, CSS, JS)
│   ├── index.html         # Tab-based UI (Search / Pipeline)
│   ├── styles.css
│   └── app.js
├── mcp_search.py          # MCP server for IDE integration
├── vectordb/              # LanceDB vector store + FTS index (auto-created)
├── sessions.db            # SQLite DB for chat sessions (auto-created, gitignored)
├── SharePoint/            # Files copied from OneDrive/SharePoint
└── <project>/             # One folder per recording project
    ├── *.m4a              # Original audio files
    ├── *.pdf/docx/xlsx/…  # Uploaded documents
    ├── *.eml/*.msg        # Email files
    ├── transcripts/       # Auto-generated transcripts (.txt)
    └── notes/             # AI-generated structured notes (.docx)
```

## Quick Start

```bash
# 1. Start Ollama (if not already running)
open -a Ollama

# 2. Start the web app
uvicorn web_app:app --reload --port 8001

# 3. Open http://127.0.0.1:8001
```

Use the **Pipeline tab** to upload files and run the full pipeline, or the **Search tab** to query your archive.

## Pipeline

### 1. Transcription (`transcribe.py`)

Converts `.m4a` audio files to text transcripts using MLX Whisper.

- **Model**: `mlx-community/whisper-large-v3-turbo`
- **Output**: `<project>/transcripts/*.txt`

### 2. Document Extraction (`pipeline.py → run_extract`)

Extracts text from uploaded documents (PDF, DOCX, XLSX, PPTX, EML, MSG).

- Metadata extraction: creation dates from PDF metadata, DOCX/XLSX/PPTX core properties, email Date headers
- HTML email bodies converted to plain text
- Email headers (Subject, From, To, Date) preserved in extracted text
- Spreadsheet data formatted as tab-separated rows with sheet names
- **Output**: `<project>/transcripts/*.txt`

### 3. Note Generation (`notes.py`)

Generates structured meeting notes from audio transcripts.

- **Model**: `mlx-community/Qwen3.5-9B-MLX-4bit`
- **Output**: `<project>/notes/*.docx`

### 4. Embedding (`embed.py`)

Chunks text using sentence-aware splitting, generates embeddings via Ollama, stores them in LanceDB with a full-text search index.

- **Model**: `nomic-embed-text` (via Ollama, local)
- **Store**: `vectordb/` (LanceDB with FTS index)
- **Chunking**: Sentence-boundary splitting, 400–700 words per chunk, 2-sentence overlap
- **Max chunk**: 2000 chars after whitespace normalization (fits nomic's 8192 token context)
- **Email headers** are kept attached to their body content in the first chunk
- **Schema fields**: `text`, `vector`, `source`, `type`, `chunk_index`, `created`, `level`, `section_index`
- **Levels**: `chunk` (original text), `section` (summary of 5 chunks), `document` (summary of all sections)
- **Incremental**: Tracks file mtimes in `manifest.json`, only re-embeds modified files. Use `--full` for a complete rebuild.

### 5. Summarization (`summarize.py`)

Generates hierarchical summaries for the retrieval system. Runs after embedding.

- **Section summaries**: Groups every 5 chunks per source, generates a 3–5 sentence summary of each group
- **Document summaries**: Combines section summaries into a 4–8 sentence overview per source
- **Large document handling**: Sources with 200+ sections use representative sampling
- **Incremental**: Tracks content hashes in `summary_manifest.json`, only re-summarizes changed sources
- **Crash-safe resume**: Manifest saved after each source completes — restarts skip already-summarized sources instead of starting over
- **Full rebuild**: `--full` flag for complete re-summarization
- **Fallback**: Truncated text used if LLM summarization fails
- **Model**: `qwen3:14b` (via Ollama)

### 6. Search (`search_core.py`)

Hybrid retrieval combining vector search, BM25 full-text search, and hierarchical document filtering.

- **Embedding**: `nomic-embed-text` (via Ollama, local)
- **Answer generation**: `qwen3:14b` (via Ollama, streaming, local)
- **Default sources**: 7 chunks retrieved per query
- **Retrieval pipeline**:
  1. **Hierarchical filtering** — Top 10 documents identified via document-level summaries, then chunk search scoped to those sources (auto-falls back to flat search if no summaries exist)
  2. **Hybrid search** — Vector cosine + BM25 full-text search run in parallel
  3. **Reciprocal Rank Fusion (RRF)** — Merges vector and FTS results with `k=60`
  4. **Adjacent chunk expansion** — Retrieves ±1 neighboring chunks for richer context
  5. **Deduplication** — Overlapping text between adjacent chunks is merged
- **Follow-up handling**: Short follow-ups and pronoun references are reformulated into standalone queries using conversation context
- **Context safety**: `truncate: false` prevents Ollama from silently dropping messages; explicit `num_ctx` set per model to use full context window
- **Context overflow recovery**: Catches 400 errors, triggers compaction, retries

## Web UI

Tab-based interface with two views:

### Search tab

Chat interface with a session sidebar and streaming responses.

- **Session sidebar** — Persistent chat sessions saved to SQLite. Auto-create on first message (titled from query). Switch, rename, delete, or start new chats with the "+" button.
- **Model selector** — Dropdown of available Ollama models with context window display and description tooltips. Embed models auto-hidden.
- **Think toggle** — Enable reasoning mode for models that support it (Qwen3: optional, DeepSeek-R1: always on). Thinking blocks are streamed live then stripped from the final answer.
- **Sources control** — Number of chunks to retrieve (default 7).
- **Creativity slider** — Temperature from 0 to 1.5 (default 0.3).
- **Token counter** — Shows cumulative prompt + completion tokens vs. model context window. Turns yellow at 75%, red at 90%.
- **Context compaction** — When token usage exceeds 75% of the model's context window, older conversation turns are automatically summarized into a compact summary (2–4 sentences). The 4 most recent exchanges are kept verbatim. Compaction state persists to the session.
- **Context overflow handling** — If a request exceeds the context window, the failed message is removed, the query is restored to the input, and compaction runs automatically.
- **Retrieved context** — Source cards showing each retrieved chunk with source file, type badge, created date, and distance score.
- **Markdown rendering** — Headers, bold, italic, code blocks, and lists rendered client-side.

### Pipeline tab

- **Drag-and-drop file upload** with project folder organization
- **File status table** with folder sub-tabs and per-file pipeline status
- **Pipeline action buttons** (Transcribe, Extract, Notes, Embed, Summarize, Run All) with real-time SSE progress

## Sessions

Chat sessions are persisted to SQLite (`sessions.db`, auto-created on first use, WAL mode).

- **Auto-create**: A new session is created when you send your first message
- **Auto-save**: Each user/assistant exchange is saved immediately
- **Settings per session**: Model, temperature, sources, think toggle, conversation summary, and cumulative token count are stored and restored when switching sessions
- **Compaction persistence**: After compaction, the summary and trimmed messages are saved to the session
- **Page refresh safe**: Sessions survive page refreshes and server restarts
- **Mobile**: Session sidebar is hidden on screens under 640px

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/search` | POST | Non-streaming search |
| `/api/search/stream` | POST | SSE streaming search with history, temperature, model |
| `/api/models` | GET | List available models with context windows |
| `/api/compact` | POST | Summarize conversation history |
| `/api/files` | GET | List all files with pipeline status |
| `/api/upload` | POST | File upload with project folder (500 MB limit) |
| `/api/pipeline/{step}` | GET | SSE streaming pipeline step (transcribe/extract/notes/embed/summarize/all) |
| `/api/sessions` | GET | List sessions with pagination |
| `/api/sessions/{id}` | GET/PUT/DELETE | Session CRUD |
| `/api/sessions/{id}/messages` | POST | Add messages to session |
| `/api/sessions/{id}/compact` | PUT | Save compacted session state |

## CLI Usage

### Complete Pipeline (Recommended)

```bash
# Run everything: transcribe → extract → notes → embed → summarize
python pipeline.py

# This is the easiest way to process new files
```

### Individual Steps

```bash
# Transcribe .m4a audio files to text
python transcribe.py

# Extract text from PDFs, DOCX, emails, etc.
# (This runs automatically as part of pipeline.py)

# Generate structured meeting notes from transcripts
python notes.py

# Embed all transcripts/documents into vector DB (incremental - only new/changed files)
python embed.py

# Full rebuild of embeddings (clears DB and re-processes everything)
python embed.py --full

# Generate hierarchical summaries (incremental)
python summarize.py

# Full rebuild of summaries
python summarize.py --full
```

### Searching

```bash
# Basic search
python search.py "how does the indexing pipeline work?"

# Retrieve more sources
python search.py "GCP setup steps" --top-k 10

# Or use the web UI for a better experience:
uvicorn web_app:app --port 8001
```

## MCP Server

IDE integration via Model Context Protocol (`mcp_search.py`). Exposes a `search_recordings` tool over stdio for semantic search from VS Code / Continue.dev.

Configure in `.continue/mcpServers/recording-search.yaml`.

## SharePoint Files

Files from SharePoint/OneDrive are stored locally in `Recordings/SharePoint/`. Due to macOS File Provider restrictions, files must be copied via Finder (right-click > "Always Keep on This Device" first if cloud-only).

## Privacy

Everything runs locally on your machine:
- **Ollama** serves all LLM and embedding models locally
- **LanceDB** stores vectors on disk in `vectordb/`
- **No external API calls** — the only network traffic is to `localhost:11434` (Ollama)
- **No telemetry or analytics**

## Requirements

- **Ollama** running locally with models pulled:
  - `ollama pull nomic-embed-text`
  - `ollama pull qwen3:14b`
- **Python packages**: `fastapi`, `uvicorn`, `sse-starlette`, `lancedb`, `requests`, `mlx-whisper`, `mlx-lm`
- **Document packages**: `pymupdf`, `python-docx`, `openpyxl`, `python-pptx`, `extract-msg`

## Troubleshooting

### Ollama connection errors

```bash
# Check if Ollama is running
curl http://localhost:11434/api/tags
# Or: ollama list

# If not running:
# - Windows: Ollama runs as a service, check Task Manager for "ollama"
# - macOS: Run "ollama serve" or open the Ollama app
# - Linux: Run "ollama serve"
```

### Models not found

```bash
# List installed models
ollama list

# If missing, pull them:
ollama pull nomic-embed-text
ollama pull qwen3:14b
```

### Port already in use

```bash
# Change the port:
uvicorn web_app:app --reload --port 8002

# Or find what's using port 8001:
# Windows:
netstat -ano | findstr :8001

# macOS/Linux:
lsof -i :8001
```

### Search returns no results

1. Make sure you've run the embedding step: `./Recordings/embed.py`
2. Check that `vectordb/` folder exists and contains data
3. Try rebuilding: `./Recordings/embed.py --full`

### Web UI not loading

1. Check the terminal for errors
2. Verify `Recordings/web/` folder exists with `index.html`
3. Try accessing http://127.0.0.1:8001 directly (not localhost)

### Processing stuck or slow

- First model load can take 30-60 seconds
- Large files (>100MB) may take several minutes
- Check Ollama is running: look for "ollama" in Task Manager (Windows) or Activity Monitor (macOS)
- **Audio transcription (.m4a files)**: Only works on Apple Silicon Macs (M1/M2/M3) due to MLX Whisper requirement. On Windows/Intel Macs, manually transcribe audio first or upload pre-existing transcripts (.txt files)

## License

MIT — see [`LICENSE`](LICENSE).
