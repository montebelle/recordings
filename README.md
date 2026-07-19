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

## What This Does

**Upload files → Get a searchable AI assistant**

- Drop in meeting recordings (.m4a), documents (PDF, DOCX, XLSX), or emails (.eml, .msg)
- Automatically transcribes audio, extracts text, and generates structured notes
- Creates a searchable knowledge base with semantic search
- Ask questions in natural language and get AI-generated answers citing sources
- **100% local** - no data sent to external APIs, no cloud services

**Example**: Upload 50 meeting recordings → Ask "What decisions were made about the Q4 roadmap?" → Get an answer with exact meeting timestamps

---

## Quick start

```bash
# 1. Create and activate a Python virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. Install Ollama and pull models
ollama pull nomic-embed-text
ollama pull qwen3:14b

# 3. Install Python packages
pip install -r requirements.txt

# 4. Confirm Ollama is up and both models are present
ollama list

# 5. Start the web app
python -m uvicorn web_app:app --reload --port 8001

# 6. Open http://127.0.0.1:8001 and upload files in the Pipeline tab
```

---

## Install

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

## How it works

```mermaid
flowchart TD
    A["Audio recordings"] --> T
    D["Docs and email<br/>pdf, docx, xlsx, pptx, eml, msg"] --> X

    subgraph pipe ["pipeline.py — five stages"]
        T["transcribe.py<br/>MLX Whisper"] --> X["extract text"]
        X --> N["notes.py<br/>structured notes via mlx-lm"]
        N --> E["embed.py<br/>chunk and embed"]
        E --> S["summarize.py<br/>section + document summaries"]
    end

    S --> V[("LanceDB<br/>chunk / section / document")]
    V --> W["web_app.py<br/>local web UI"]
    V --> C["search.py<br/>CLI"]
    V --> M["mcp_search.py<br/>MCP server for an IDE assistant"]
```

Each stage is resumable and skips work already done, so re-running the pipeline after adding files only processes the new ones. Nothing in this path makes a network call except to your local Ollama instance.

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

## MCP Server

IDE integration via Model Context Protocol (`mcp_search.py`). Exposes a `search_recordings` tool over stdio for semantic search from VS Code / Continue.dev.

Configure in `.continue/mcpServers/recording-search.yaml`.

## SharePoint Files

Files from SharePoint/OneDrive are stored locally in `Recordings/SharePoint/`. Due to macOS File Provider restrictions, files must be copied via Finder (right-click > "Always Keep on This Device" first if cloud-only).

## Documentation

| Page | Covers |
|---|---|
| [Pipeline](docs/pipeline.md) | The five stages in detail, and common workflows |
| [Web UI, sessions, and API](docs/web-ui.md) | Browser interface, chat sessions, HTTP endpoints |
| [CLI usage](docs/cli.md) | Command-line search and pipeline invocation |
| [Troubleshooting](docs/troubleshooting.md) | Known issues and fixes |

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

## License

MIT — see [`LICENSE`](LICENSE).
