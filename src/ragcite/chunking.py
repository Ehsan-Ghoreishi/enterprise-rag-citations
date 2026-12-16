"""Stage 2: split documents into overlapping word windows. The title is prepended to every chunk."""
from __future__ import annotations


def window_starts(n_words: int, size: int, overlap: float = 0.2) -> list[int]:
    """Start index of each window. The last window ends exactly at the end of the text (no tiny tail window)."""
    if size <= 0 or not 0 <= overlap < 1:
        raise ValueError("size must be positive and 0 <= overlap < 1")
    if n_words <= size:
        return [0]
    stride = max(1, int(size * (1 - overlap)))
    starts = list(range(0, n_words - size, stride))
    starts.append(n_words - size)
    return sorted(set(starts))


def chunk_document(doc_id: str, title: str, content: str, size: int, overlap: float = 0.2) -> list[dict]:
    """[{chunk_id, doc_id, n, text}]; text = title + newline + window of `size` words (a short document stays whole)."""
    words = content.split()
    out = []
    for n, s in enumerate(window_starts(len(words), size, overlap)):
        body = " ".join(words[s:s + size])
        out.append({"chunk_id": f"{doc_id}#{n}", "doc_id": doc_id, "n": n, "text": f"{title}\n{body}" if title else body})
    return out
