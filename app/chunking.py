"""Text cleaning and chunking. Handles English and Hindi (Devanagari danda '।' as sentence end)."""
from __future__ import annotations

import re

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?\u0964])\s+")  # \u0964 = Devanagari danda


def clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    text = re.sub(r"[ \t\f\v]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _hard_split(text: str, size: int) -> list[str]:
    """Group words, leaving oversized tokens for the overlapping window."""
    parts: list[str] = []
    current = ""
    for word in text.split(" "):
        if len(word) > size:
            if current:
                parts.append(current)
                current = ""
            parts.append(word)
        elif not current:
            current = word
        elif len(current) + 1 + len(word) <= size:
            current += " " + word
        else:
            parts.append(current)
            current = word
    if current:
        parts.append(current)
    return parts


def _split_long_paragraph(paragraph: str, size: int) -> list[str]:
    out: list[str] = []
    for sentence in _SENTENCE_SPLIT.split(paragraph):
        sentence = sentence.strip()
        if not sentence:
            continue
        out.extend([sentence] if len(sentence) <= size else _hard_split(sentence, size))
    return out


def split_text(text: str, chunk_size: int = 800, overlap: int = 120) -> list[str]:
    """Split text into chunks of at most `chunk_size` characters.

    Paragraphs are kept together where possible, long paragraphs are split on sentence
    boundaries, and consecutive chunks share `overlap` characters so facts that sit on a
    chunk boundary are not lost.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")

    text = clean_text(text)
    if not text:
        return []

    units: list[str] = []
    for paragraph in re.split(r"\n\s*\n", text):
        paragraph = re.sub(r"\s*\n\s*", " ", paragraph).strip()
        if not paragraph:
            continue
        if len(paragraph) <= chunk_size:
            units.append(paragraph)
        else:
            units.extend(_split_long_paragraph(paragraph, chunk_size))

    chunks: list[str] = []
    current = ""
    for unit in units:
        if len(current) > overlap and len(current) + 1 + len(unit) > chunk_size:
            chunks.append(current)
            current = current[-overlap:] if overlap else ""
        current = f"{current} {unit}" if current else unit
        start = 0
        while len(current) - start > chunk_size:
            chunks.append(current[start : start + chunk_size])
            start += chunk_size - overlap
        current = current[start:]
    if current:
        chunks.append(current)
    return chunks
