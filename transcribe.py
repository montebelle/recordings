#!/usr/bin/env python3
"""Transcribe audio recordings using MLX Whisper.

Loads the model once and processes all audio files sequentially.
"""

import sys
from pathlib import Path

import mlx_whisper

WHISPER_MODEL = "mlx-community/whisper-large-v3-turbo"


def main():
    recordings_dir = Path(__file__).parent

    # Find all audio files
    audio_files = sorted(recordings_dir.rglob("*.m4a"))
    if not audio_files:
        print("No audio files found.")
        sys.exit(0)

    print(f"Found {len(audio_files)} audio files. Model will load on first transcription.")

    for audio_path in audio_files:
        transcripts_dir = audio_path.parent / "transcripts"
        transcripts_dir.mkdir(exist_ok=True)

        output_file = transcripts_dir / f"{audio_path.stem}.txt"

        print(f"=== Transcribing: {audio_path} ===")
        result = mlx_whisper.transcribe(
            str(audio_path),
            path_or_hf_repo=WHISPER_MODEL,
            verbose=False,
        )

        output_file.write_text(result["text"])
        print(f"=== Done: {output_file} ===")


if __name__ == "__main__":
    main()
