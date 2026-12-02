"""Turn uploaded bytes into (page_number, text) pairs, then into overlapping word-window chunks."""

import io
import re
from dataclasses import dataclass

from pypdf import PdfReader

SUPPORTED = {"application/pdf", "text/plain", "text/markdown"}


class UnsupportedDocument(ValueError):
    pass


def extract_pages(raw: bytes, content_type: str) -> list[tuple[int | None, str]]:
    if content_type == "application/pdf":
        reader = PdfReader(io.BytesIO(raw))
        return [(i + 1, page.extract_text() or "") for i, page in enumerate(reader.pages)]
    if content_type in ("text/plain", "text/markdown"):
        try:
            return [(None, raw.decode("utf-8"))]
        except UnicodeDecodeError as exc:
            raise UnsupportedDocument("Text files must be UTF-8.") from exc
    raise UnsupportedDocument(f"Unsupported content type {content_type!r}.")


@dataclass
class ChunkDraft:
    ordinal: int
    page: int | None
    text: str


def chunk_pages(pages: list[tuple[int | None, str]], words_per_chunk: int, overlap: int) -> list[ChunkDraft]:
    """Sliding word windows per page. Overlap keeps a sentence that straddles a boundary
    retrievable from both sides; chunking per page keeps page citations exact."""
    if overlap >= words_per_chunk:
        raise ValueError("overlap must be smaller than the chunk size")
    drafts: list[ChunkDraft] = []
    step = words_per_chunk - overlap
    for page, text in pages:
        words = re.sub(r"\s+", " ", text).strip().split(" ")
        if words == [""]:
            continue
        for start in range(0, len(words), step):
            window = words[start : start + words_per_chunk]
            drafts.append(ChunkDraft(ordinal=len(drafts), page=page, text=" ".join(window)))
            if start + words_per_chunk >= len(words):
                break
    return drafts
