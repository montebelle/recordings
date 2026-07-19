# Troubleshooting

[← back to README](../README.md)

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
