"""Text chunking and tokenisation helpers."""

from __future__ import annotations

import re
from dataclasses import dataclass

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")

# Small English stopword list (kept inline to avoid an NLTK dependency).
STOPWORDS: frozenset[str] = frozenset(
    """a an and are as at be but by for from has have he her his i if in into is it its
    me my not of on or our she so than that the their them then there these they this to
    was we were what when where which who why will with you your do does did can could
    would should been being am about""".split()
)


def tokenize(text: str, remove_stopwords: bool = True) -> list[str]:
    """Lowercase alphanumeric tokenisation used by the BM25 index."""
    toks = _TOKEN_RE.findall(text.lower())
    if remove_stopwords:
        toks = [t for t in toks if t not in STOPWORDS]
    return toks


@dataclass(frozen=True)
class Chunk:
    doc_id: str
    chunk_idx: int
    text: str


def fixed_size_chunks(doc_id: str, text: str, chunk_words: int, overlap: int = 0) -> list[Chunk]:
    """Split ``text`` into windows of ``chunk_words`` whitespace tokens.

    This is the "naive" strategy most RAG tutorials ship with: it ignores
    sentence boundaries and document structure entirely.
    """
    if chunk_words <= 0:
        raise ValueError("chunk_words must be positive")
    if not 0 <= overlap < chunk_words:
        raise ValueError("overlap must be in [0, chunk_words)")
    words = text.split()
    if not words:
        return [Chunk(doc_id, 0, "")]
    step = chunk_words - overlap
    chunks: list[Chunk] = []
    for i, start in enumerate(range(0, len(words), step)):
        chunks.append(Chunk(doc_id, i, " ".join(words[start : start + chunk_words])))
        if start + chunk_words >= len(words):
            break
    return chunks
