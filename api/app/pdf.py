"""Turn a PDF into page-numbered text chunks."""

from __future__ import annotations

import io
import re
import unicodedata
from dataclasses import dataclass

from pypdf import PdfReader
from pypdf.errors import PdfReadError


class PdfError(ValueError):
    """The file can't be used: not a PDF, locked, too long, or no text."""


@dataclass(frozen=True)
class Page:
    number: int
    text: str


@dataclass(frozen=True)
class Chunk:
    index: int
    page: int
    text: str


_HYPHEN_BREAK = re.compile(r"(\w)-\n(\w)")
_SPACE = re.compile(r"\s+")
_QUOTES = str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'", "—": " - ", "–": "-"})


def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).translate(_QUOTES)
    text = _HYPHEN_BREAK.sub(r"\1\2", text)
    text = text.replace("�", "'")
    return _SPACE.sub(" ", text).strip()


def read_pdf(data: bytes, max_pages: int) -> list[Page]:
    if not data.startswith(b"%PDF"):
        raise PdfError("This file is not a PDF.")
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):
            raise PdfError("This PDF is password protected.")
        if len(reader.pages) > max_pages:
            raise PdfError(f"This PDF has {len(reader.pages)} pages. The limit is {max_pages}.")
        pages = [Page(i + 1, clean_text(p.extract_text() or "")) for i, p in enumerate(reader.pages)]
    except PdfError:
        raise
    except (PdfReadError, ValueError, KeyError, TypeError) as exc:
        raise PdfError("This PDF could not be read.") from exc
    if sum(len(p.text) for p in pages) < 200:
        raise PdfError("This PDF has almost no selectable text. Scanned documents are not supported yet.")
    return pages


def chunk_pages(pages: list[Page], size: int = 480, overlap: int = 90) -> list[Chunk]:
    """Split each page into chunks of about `size` characters.

    Chunks never cross a page, so every chunk has one page number to cite.
    The embedding model reads about 128 tokens, which is roughly 480
    characters of Malay or English legal text.
    """
    chunks: list[Chunk] = []
    for page in pages:
        words = page.text.split(" ")
        current: list[str] = []
        length = 0
        for word in words:
            if not word:
                continue
            if current and length + len(word) + 1 > size:
                chunks.append(Chunk(len(chunks), page.number, " ".join(current)))
                tail: list[str] = []
                tail_len = 0
                for w in reversed(current):
                    if tail_len + len(w) + 1 > overlap:
                        break
                    tail.insert(0, w)
                    tail_len += len(w) + 1
                current, length = tail, tail_len
            current.append(word)
            length += len(word) + 1
        if current and (length > 40 or not chunks or chunks[-1].page != page.number):
            chunks.append(Chunk(len(chunks), page.number, " ".join(current)))
    return chunks
