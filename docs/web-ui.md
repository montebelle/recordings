# Web UI, sessions, and API

[← back to README](../README.md)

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
