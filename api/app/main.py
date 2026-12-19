"""TanyaDokumen HTTP API."""

from __future__ import annotations

import logging
import os
import re
import threading
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from fastapi import FastAPI, File, Header, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import rag
from .config import Settings, load_settings
from .embed import Embedder
from .ingest import load_samples, ingest
from .llm import GROQ_URL, LLM, GeminiClient, LLMError, OpenAICompatClient
from .pdf import PdfError
from .store import Document, Store

log = logging.getLogger("tanyadokumen")
KL = ZoneInfo("Asia/Kuala_Lumpur")
_SESSION = re.compile(r"^[A-Za-z0-9-]{16,64}$")


class AskBody(BaseModel):
    question: str = Field(min_length=2, max_length=500)
    document_ids: list[str] = Field(min_length=1, max_length=6)


def public_doc(doc: Document, ttl_hours: int) -> dict:
    out = {
        "id": doc.id,
        "title": doc.title,
        "filename": doc.filename,
        "pages": doc.pages,
        "chunks": doc.chunks,
        "sample": doc.sample,
        "source_url": doc.source_url,
        "created_at": doc.created_at.isoformat(),
    }
    if not doc.sample:
        out["expires_at"] = (doc.created_at + timedelta(hours=ttl_hours)).isoformat()
    return out


def client_ip(request: Request) -> str:
    # Behind Coolify's Traefik the right-most X-Forwarded-For entry is the one the
    # proxy added. Anything to its left came from the client and can be forged.
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[-1].strip()
    return request.client.host if request.client else "unknown"


def session_of(value: str | None, required: bool = False) -> str | None:
    if value and _SESSION.match(value):
        return value
    if required:
        raise HTTPException(400, "Missing or invalid X-Session header.")
    return None


def create_app(settings: Settings, store: Store, embedder: Embedder, llm: LLM | None,
               background: bool = True) -> FastAPI:
    state = {"samples": "loading" if settings.seed_samples else "off"}
    stop = threading.Event()

    def seed() -> None:
        docs = load_samples(store, embedder)
        state["samples"] = "ready" if docs else "failed"

    def cleanup() -> None:
        while not stop.wait(1800):
            try:
                cutoff = datetime.now(timezone.utc) - timedelta(hours=settings.upload_ttl_hours)
                removed = store.delete_uploads_before(cutoff)
                if removed:
                    log.info("removed %d expired uploads", removed)
            except Exception as exc:
                log.warning("cleanup failed: %s", exc)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if background:
            if settings.seed_samples:
                threading.Thread(target=seed, name="seed", daemon=True).start()
            threading.Thread(target=cleanup, name="cleanup", daemon=True).start()
        yield
        stop.set()

    app = FastAPI(title="TanyaDokumen", lifespan=lifespan, docs_url="/api/docs", openapi_url="/api/openapi.json")
    app.state.store = store
    app.state.seed_state = state

    def quota(key: str, limit: int, message: str) -> None:
        today = datetime.now(KL).date()
        if store.bump_usage(key, today) > limit:
            raise HTTPException(429, message)

    @app.get("/api/health")
    def health():
        return {
            "ok": True,
            "samples": state["samples"],
            "ai": llm is not None,
            "model": llm.model if llm else None,
            **store.counts(),
        }

    @app.get("/api/config")
    def config():
        return {
            "max_upload_mb": settings.max_upload_mb,
            "max_pages": settings.max_pages,
            "max_uploads_per_session": settings.max_uploads_per_session,
            "upload_ttl_hours": settings.upload_ttl_hours,
            "questions_per_day": settings.questions_per_ip_per_day,
            "ai": llm is not None,
            "samples": state["samples"],
        }

    @app.get("/api/documents")
    def documents(x_session: str | None = Header(default=None)):
        owner = session_of(x_session)
        return {"documents": [public_doc(d, settings.upload_ttl_hours) for d in store.visible_documents(owner)]}

    @app.post("/api/documents", status_code=201)
    def upload(request: Request, file: UploadFile = File(...), x_session: str | None = Header(default=None)):
        owner = session_of(x_session, required=True)
        if store.count_owned(owner) >= settings.max_uploads_per_session:
            raise HTTPException(409, f"You can keep {settings.max_uploads_per_session} documents at a time. Remove one first.")
        limit = settings.max_upload_mb * 1024 * 1024
        data = file.file.read(limit + 1)
        if len(data) > limit:
            raise HTTPException(413, f"The file is larger than {settings.max_upload_mb} MB.")
        quota(f"upload:{client_ip(request)}", settings.uploads_per_ip_per_day,
              "You've reached today's upload limit for this demo. Try again tomorrow.")
        try:
            doc = ingest(store, embedder, data, file.filename or "document.pdf", owner=owner, max_pages=settings.max_pages)
        except PdfError as exc:
            raise HTTPException(422, str(exc)) from exc
        return public_doc(doc, settings.upload_ttl_hours)

    @app.delete("/api/documents/{doc_id}", status_code=204)
    def remove(doc_id: str, x_session: str | None = Header(default=None)):
        owner = session_of(x_session, required=True)
        doc = store.get_document(doc_id)
        if not doc or doc.sample or doc.owner != owner:
            raise HTTPException(404, "Document not found.")
        store.delete_document(doc_id)

    @app.post("/api/ask")
    def ask(body: AskBody, request: Request, x_session: str | None = Header(default=None)):
        owner = session_of(x_session)
        docs = []
        for doc_id in dict.fromkeys(body.document_ids):
            doc = store.get_document(doc_id)
            if not doc or not (doc.sample or (owner and doc.owner == owner)):
                raise HTTPException(404, "One of the selected documents no longer exists.")
            docs.append(doc)
        quota(f"ask:{client_ip(request)}", settings.questions_per_ip_per_day,
              "You've reached today's question limit for this demo. Try again tomorrow.")
        quota("ask:all", settings.questions_per_day, "The demo has reached its daily question limit. Try again tomorrow.")
        try:
            result = rag.answer(body.question.strip(), docs, store, embedder, llm)
        except LLMError as exc:
            raise HTTPException(503 if exc.busy else 502, str(exc)) from exc
        return result.to_dict()

    @app.exception_handler(HTTPException)
    async def http_error(_: Request, exc: HTTPException):
        return JSONResponse({"error": exc.detail}, status_code=exc.status_code, headers=getattr(exc, "headers", None))

    web = Path(settings.web_dir) if settings.web_dir else None
    if web and (web / "index.html").exists():
        app.mount("/assets", StaticFiles(directory=web / "assets"), name="assets")

        @app.get("/{path:path}", include_in_schema=False)
        def spa(path: str):
            if path.startswith("api/"):
                raise HTTPException(404, "Not found.")
            file = (web / path).resolve()
            if path and file.is_file() and web.resolve() in file.parents:
                return FileResponse(file)
            return FileResponse(web / "index.html", headers={"Cache-Control": "no-cache"})

    return app


def make_llm(settings: Settings) -> LLM | None:
    """Groq when its key is set, else Gemini, else no AI (the app then shows passages only)."""
    if settings.groq_api_key:
        client = OpenAICompatClient(settings.groq_api_key, settings.groq_model, base_url=GROQ_URL)
        try:
            client.choose_model()
        except Exception as exc:  # the app still starts; a bad key shows up on the first question
            log.warning("could not list AI models: %s", exc)
        return client
    if settings.gemini_api_key:
        return GeminiClient(settings.gemini_api_key, settings.gemini_model)
    return None


def build() -> FastAPI:
    """Entry point for uvicorn: `uvicorn app.main:build --factory`."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    settings = load_settings()
    from .embed import FastEmbedder
    from .store import MemoryStore, PgStore

    store = PgStore(settings.database_url) if settings.database_url else MemoryStore()
    threads = os.environ.get("EMBED_THREADS")
    embedder = FastEmbedder(cache_dir=settings.model_cache, threads=int(threads) if threads else None)
    llm = make_llm(settings)
    log.info("store=%s ai=%s", type(store).__name__, llm.model if llm else "off")
    return create_app(settings, store, embedder, llm)
