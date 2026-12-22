import re

from app.schemas import ChunkingStrategy


def fixed_chunks(text: str, size: int, overlap: int) -> list[str]:
    """Sliding character window with overlap."""
    if not 0 <= overlap < size:
        raise ValueError("overlap must be >= 0 and smaller than size")
    chunks: list[str] = []
    for start in range(0, len(text), size - overlap):
        chunks.append(text[start : start + size].strip())
        if start + size >= len(text):
            break
    return [c for c in chunks if c]


def sentence_chunks(text: str, size: int) -> list[str]:
    """Pack whole sentences into chunks of at most `size` characters."""
    sentences = re.split(r"(?<=[.!?।])\s+|\n{2,}", text)
    chunks: list[str] = []
    current = ""
    for sentence in (s.strip() for s in sentences):
        if not sentence:
            continue
        if len(current) + len(sentence) + 1 <= size:
            current = f"{current} {sentence}".strip()
            continue
        if current:
            chunks.append(current)
        if len(sentence) <= size:
            current = sentence
        else:  # a single oversized sentence falls back to fixed windows
            chunks.extend(fixed_chunks(sentence, size, 0))
            current = ""
    if current:
        chunks.append(current)
    return chunks


def chunk_text(text: str, strategy: ChunkingStrategy, size: int, overlap: int) -> list[str]:
    if strategy is ChunkingStrategy.FIXED:
        return fixed_chunks(text, size, overlap)
    return sentence_chunks(text, size)
