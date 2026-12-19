"""PDF bytes in, searchable document out. Also loads the sample documents."""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import httpx

from .embed import Embedder
from .pdf import chunk_pages, read_pdf
from .store import Document, Store, new_id

log = logging.getLogger("tanyadokumen")


def title_from_filename(filename: str) -> str:
    stem = re.sub(r"\.pdf$", "", filename.strip(), flags=re.I)
    stem = re.sub(r"[_]+", " ", stem)
    stem = re.sub(r"\s+", " ", stem).strip()
    return (stem or "Untitled document")[:120]


def ingest(store: Store, embedder: Embedder, data: bytes, filename: str, *, title: str | None = None,
           owner: str | None = None, sample: bool = False, source_url: str | None = None,
           max_pages: int = 80) -> Document:
    pages = read_pdf(data, max_pages=max_pages)
    chunks = chunk_pages(pages)
    vectors = embedder.embed([c.text for c in chunks])
    doc = Document(
        id=new_id(),
        title=title or title_from_filename(filename),
        filename=filename[:200],
        sha256=hashlib.sha256(data).hexdigest(),
        pages=len(pages),
        chunks=len(chunks),
        sample=sample,
        owner=owner,
        source_url=source_url,
    )
    store.add_document(doc, chunks, vectors)
    return doc


@dataclass(frozen=True)
class Sample:
    title: str
    filename: str
    url: str
    sha256: str | None = None


# Public Malaysian laws. Copies ship in api/samples so the app does not depend on government
# sites being reachable from the server; the URL is the source shown to users and the fallback.
SAMPLES_DIR = Path(__file__).resolve().parent.parent / "samples"

SAMPLES = [
    Sample(
        title="Employment Act 1955 (Act 265)",
        filename="employment-act-1955.pdf",
        url="https://jtksm.mohr.gov.my/sites/default/files/2023-11/Akta%20Kerja%201955%20(Akta%20265).pdf",
    ),
    Sample(
        title="Akta Perlindungan Data Peribadi 2010 (Akta 709)",
        filename="akta-perlindungan-data-peribadi-2010.pdf",
        url="https://jknsabah.moh.gov.my/hkm/images/PDPA/pdpa-2010.pdf",
    ),
]


def load_samples(store: Store, embedder: Embedder, samples: list[Sample] = SAMPLES,
                 fetch: Callable[[str], bytes] | None = None, max_pages: int = 400) -> list[Document]:
    """Index each sample once, from the bundled copy or its URL. Safe to run on every start."""

    def default_fetch(url: str) -> bytes:
        res = httpx.get(url, follow_redirects=True, timeout=120, headers={"User-Agent": "TanyaDokumen/1.0"})
        res.raise_for_status()
        return res.content

    def bundled_or_fetch(sample: Sample) -> bytes:
        local = SAMPLES_DIR / sample.filename
        return local.read_bytes() if local.is_file() else default_fetch(sample.url)

    get = (lambda s: fetch(s.url)) if fetch else bundled_or_fetch
    loaded = []
    for sample in samples:
        try:
            data = get(sample)
            sha = hashlib.sha256(data).hexdigest()
            existing = store.find_sample(sha)
            if existing:
                loaded.append(existing)
                continue
            doc = ingest(store, embedder, data, sample.filename, title=sample.title, sample=True,
                         source_url=sample.url, max_pages=max_pages)
            log.info("indexed sample %s: %d pages, %d chunks", doc.title, doc.pages, doc.chunks)
            loaded.append(doc)
        except Exception as exc:  # one bad sample must not stop the app
            log.warning("could not load sample %s: %s", sample.title, exc)
    return loaded
