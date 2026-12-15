"""
Copyright 2024-2026 Komi AI

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

"""Knowledge chunking (P0).

Every ingestion path (PDF, website, pasted text) funnels through this module so
a stored row is one answerable unit: ~700 characters with ~100 characters of
overlap, split on sentence boundaries.

Why not agno's ``FixedSizeChunking``: it only breaks on ASCII whitespace, and
Chinese text has none, so a Chinese paragraph is hard-cut mid-sentence and the
two halves lose their meaning. Here the cut prefers ``。！？；``/newline and only
falls back to a hard cut when no boundary exists in the tail of the window.

Chunk ids follow agno's ``<page>_<n>`` convention, which is what
``page_editor.PAGE_ID_EXPR`` strips to group chunks back into a page.
"""

from typing import List, Optional

from agno.document.base import Document
from agno.document.chunking.strategy import ChunkingStrategy

from app.core.config import settings

# Preferred cut points, strongest first. A cut lands *after* the matched char.
_SENTENCE_BOUNDARY = "。！？；!?;\n"
_SECONDARY_BOUNDARY = "，,、 \t"

# Never cut in the first 60% of the window — a boundary there would waste most
# of the budget and produce tiny chunks.
_TAIL_RATIO = 0.6


def _find_cut(text: str, start: int, end: int) -> int:
    """Return the offset to cut at, preferring a sentence boundary before ``end``."""
    window_start = start + int((end - start) * _TAIL_RATIO)

    best = -1
    for char in _SENTENCE_BOUNDARY:
        idx = text.rfind(char, window_start, end)
        if idx > best:
            best = idx
    if best >= window_start:
        return best + 1

    # No sentence end in the tail (common for a long table row or list): fall
    # back to a comma/space so words are not sliced in half.
    for char in _SECONDARY_BOUNDARY:
        idx = text.rfind(char, window_start, end)
        if idx > best:
            best = idx
    if best >= window_start:
        return best + 1

    return end


def split_text(
    content: str,
    chunk_size: Optional[int] = None,
    overlap: Optional[int] = None,
) -> List[str]:
    """Split ``content`` into overlapping, boundary-aligned chunks."""
    text = (content or "").strip()
    if not text:
        return []

    size = chunk_size or settings.KB_CHUNK_SIZE
    size = max(200, size)
    ov = settings.KB_CHUNK_OVERLAP if overlap is None else overlap
    # An overlap >= size would not advance the cursor; cap it at half a chunk.
    ov = max(0, min(ov, size // 2))

    if len(text) <= size:
        return [text]

    chunks: List[str] = []
    start = 0
    length = len(text)
    while start < length:
        end = min(start + size, length)
        if end < length:
            end = _find_cut(text, start, end)
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= length:
            break
        # Step back `ov` characters so the next chunk re-reads the tail of this one.
        next_start = end - ov
        start = next_start if next_start > start else end

    return chunks


def chunk_document(
    document: Document,
    chunk_size: Optional[int] = None,
    overlap: Optional[int] = None,
) -> List[Document]:
    """Return ``document`` split into chunk documents (unchanged when it fits).

    A document that fits in one chunk keeps its original id, so short text
    sources and single-paragraph pages keep the id they were stored with.
    """
    pieces = split_text(document.content, chunk_size, overlap)
    if len(pieces) <= 1:
        return [document]

    base_id = document.id or document.name
    chunk_count = len(pieces)
    chunked: List[Document] = []
    for index, piece in enumerate(pieces, start=1):
        meta_data = dict(document.meta_data or {})
        meta_data["chunk"] = index
        meta_data["chunk_size"] = len(piece)
        meta_data["chunk_count"] = chunk_count
        chunked.append(
            Document(
                id=f"{base_id}_{index}" if base_id else None,
                name=document.name,
                meta_data=meta_data,
                content=piece,
            )
        )
    return chunked


def chunk_documents(
    documents: List[Document],
    chunk_size: Optional[int] = None,
    overlap: Optional[int] = None,
) -> List[Document]:
    """Chunk every document in ``documents`` and flatten the result."""
    chunked: List[Document] = []
    for document in documents:
        chunked.extend(chunk_document(document, chunk_size, overlap))
    return chunked


class KBChunkingStrategy(ChunkingStrategy):
    """agno reader strategy that applies :func:`chunk_document`."""

    def __init__(self, chunk_size: Optional[int] = None, overlap: Optional[int] = None):
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk(self, document: Document) -> List[Document]:
        return chunk_document(document, self.chunk_size, self.overlap)
