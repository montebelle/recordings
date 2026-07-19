# Pipeline

[← back to README](../README.md)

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
