# CLI usage

[← back to README](../README.md)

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

## Quick Start

```bash
# 1. Start Ollama (if not already running)
open -a Ollama

# 2. Start the web app
uvicorn web_app:app --reload --port 8001

# 3. Open http://127.0.0.1:8001
```

Use the **Pipeline tab** to upload files and run the full pipeline, or the **Search tab** to query your archive.
