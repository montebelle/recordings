#!/usr/bin/env python3
"""Generate structured notes from transcripts using mlx-lm.

Loads the model once and processes all transcripts sequentially.
Outputs .docx files with proper formatting.
"""

import re
import sys
from pathlib import Path

from docx import Document
from docx.shared import Pt, Inches
from docx.enum.text import WD_LINE_SPACING
from mlx_lm import generate, load

NOTES_MODEL = "mlx-community/Qwen3.5-9B-MLX-4bit"
MAX_TOKENS = 4096

SYSTEM_PROMPT = (
    "You are an expert note-taker. Read the following meeting transcript and "
    "produce very detailed, structured notes. Include: key topics discussed, "
    "decisions made, action items, open questions, and any important context "
    "or background mentioned. Use markdown with clear headings and bullet points."
)


def clean_llm_output(text: str) -> str:
    """Strip mlx_lm artifacts and thinking blocks from raw output."""
    # Remove ========== delimiters
    text = re.sub(r"^=+\s*$", "", text, flags=re.MULTILINE)
    # Remove <think>...</think> blocks
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    # Remove mlx_lm stats lines at the end
    text = re.sub(r"^(Prompt|Generation|Peak memory):.*$", "", text, flags=re.MULTILINE)
    # Remove --- horizontal rules
    text = re.sub(r"^-{3,}\s*$", "", text, flags=re.MULTILINE)
    # Collapse multiple blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def add_formatted_text(paragraph, text: str):
    """Add text to a paragraph, handling **bold** inline markers."""
    parts = re.split(r"(\*\*.*?\*\*)", text)
    for part in parts:
        if part.startswith("**") and part.endswith("**"):
            run = paragraph.add_run(part[2:-2])
            run.bold = True
        else:
            paragraph.add_run(part)


def markdown_to_docx(markdown: str) -> Document:
    """Convert cleaned markdown text to a Word document."""
    doc = Document()

    # Set default font
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(11)
    style.paragraph_format.space_after = Pt(4)
    style.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE

    for level in range(1, 4):
        heading_style = doc.styles[f"Heading {level}"]
        heading_style.font.name = "Calibri"

    lines = markdown.split("\n")
    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        # Skip blank lines
        if not stripped:
            i += 1
            continue

        # Headings
        heading_match = re.match(r"^(#{1,3})\s+(.+)$", stripped)
        if heading_match:
            level = len(heading_match.group(1))
            title = heading_match.group(2).replace("**", "")
            doc.add_heading(title, level=level)
            i += 1
            continue

        # Bullet points (- or *)
        bullet_match = re.match(r"^(\s*)-\s+(.+)$", line)
        if bullet_match:
            indent = len(bullet_match.group(1))
            text = bullet_match.group(2)
            level = min(indent // 2, 3)
            p = doc.add_paragraph(style="List Bullet")
            p.paragraph_format.left_indent = Inches(0.25 * level)
            add_formatted_text(p, text)
            i += 1
            continue

        # Numbered lists
        num_match = re.match(r"^(\s*)\d+\.\s+(.+)$", line)
        if num_match:
            indent = len(num_match.group(1))
            text = num_match.group(2)
            level = min(indent // 3, 3)
            p = doc.add_paragraph(style="List Number")
            p.paragraph_format.left_indent = Inches(0.25 * level)
            add_formatted_text(p, text)
            i += 1
            continue

        # Regular paragraph
        p = doc.add_paragraph()
        add_formatted_text(p, stripped)
        i += 1

    return doc


def main():
    recordings_dir = Path(__file__).parent

    # Find all transcripts
    transcripts = sorted(recordings_dir.rglob("transcripts/*.txt"))
    if not transcripts:
        print("No transcripts found.")
        sys.exit(0)

    print(f"Found {len(transcripts)} transcripts. Loading model...")
    model, tokenizer = load(NOTES_MODEL)
    print("Model loaded.")

    for transcript_path in transcripts:
        project_dir = transcript_path.parent.parent
        notes_dir = project_dir / "notes"
        notes_dir.mkdir(exist_ok=True)

        notes_file = notes_dir / f"{transcript_path.stem}.docx"

        print(f"=== Generating notes: {transcript_path} ===")
        transcript_text = transcript_path.read_text()

        if hasattr(tokenizer, "apply_chat_template"):
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": transcript_text},
            ]
            prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            prompt = f"{SYSTEM_PROMPT}\n\nTRANSCRIPT:\n{transcript_text}\n\nDETAILED NOTES:"

        response = generate(model, tokenizer, prompt=prompt, max_tokens=MAX_TOKENS)
        cleaned = clean_llm_output(response)
        doc = markdown_to_docx(cleaned)
        doc.save(str(notes_file))
        print(f"=== Done: {notes_file} ===")


if __name__ == "__main__":
    main()
