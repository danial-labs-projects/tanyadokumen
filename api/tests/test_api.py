from datetime import timedelta

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.embed import HashEmbedder
from app.ingest import Sample, ingest, load_samples
from app.main import create_app
from app.store import MemoryStore

from .helpers import HOURS_PAGE, LEAVE_PAGE, MALAY_PAGE, ScriptedLLM, make_pdf

A = {"X-Session": "aaaaaaaaaaaaaaaaaaaa"}
B = {"X-Session": "bbbbbbbbbbbbbbbbbbbb"}
emb = HashEmbedder()


def make(llm=None, **overrides):
    store = MemoryStore()
    sample = ingest(store, emb, make_pdf([LEAVE_PAGE, HOURS_PAGE]), "Employment Act.pdf", sample=True)
    settings = Settings(seed_samples=False, **overrides)
    app = create_app(settings, store, emb, llm, background=False)
    return TestClient(app), store, sample


def upload(c, headers, pages=(MALAY_PAGE,), name="Polisi.pdf"):
    return c.post("/api/documents", headers=headers, files={"file": (name, make_pdf(list(pages)), "application/pdf")})


def test_health_and_config():
    c, _, _ = make(llm=ScriptedLLM())
    h = c.get("/api/health").json()
    assert h["ok"] and h["ai"] and h["model"] == "fake-model" and h["documents"] == 1
    assert c.get("/api/config").json()["max_upload_mb"] == 5


def test_samples_listed_for_everyone():
    c, _, sample = make()
    docs = c.get("/api/documents").json()["documents"]
    assert [d["id"] for d in docs] == [sample.id] and docs[0]["sample"] and "expires_at" not in docs[0]


def test_upload_is_private_to_its_session():
    c, _, sample = make()
    res = upload(c, A)
    assert res.status_code == 201, res.text
    doc = res.json()
    assert doc["title"] == "Polisi" and doc["pages"] == 1 and "expires_at" in doc
    assert {d["id"] for d in c.get("/api/documents", headers=A).json()["documents"]} == {sample.id, doc["id"]}
    assert {d["id"] for d in c.get("/api/documents", headers=B).json()["documents"]} == {sample.id}
    assert c.post("/api/ask", headers=B, json={"question": "data peribadi?", "document_ids": [doc["id"]]}).status_code == 404
    assert c.delete(f"/api/documents/{doc['id']}", headers=B).status_code == 404
    assert c.delete(f"/api/documents/{sample.id}", headers=A).status_code == 404
    assert c.delete(f"/api/documents/{doc['id']}", headers=A).status_code == 204


def test_upload_needs_session_and_pdf_and_size_limit():
    c, _, _ = make(max_upload_mb=1)
    assert upload(c, {}).status_code == 400
    assert upload(c, {"X-Session": "short"}).status_code == 400
    bad = c.post("/api/documents", headers=A, files={"file": ("x.pdf", b"not a pdf at all", "application/pdf")})
    assert bad.status_code == 422 and "not a PDF" in bad.json()["error"]
    big = c.post("/api/documents", headers=A, files={"file": ("x.pdf", b"%PDF" + b"0" * (1024 * 1024), "application/pdf")})
    assert big.status_code == 413


def test_upload_limits_per_session_and_per_ip():
    c, _, _ = make(max_uploads_per_session=1, uploads_per_ip_per_day=2)
    assert upload(c, A).status_code == 201
    assert upload(c, A).status_code == 409
    assert upload(c, B).status_code == 201
    third = upload(c, {"X-Session": "cccccccccccccccccccc"})
    assert third.status_code == 429 and "upload limit" in third.json()["error"]


def test_ask_returns_cited_answer():
    llm = ScriptedLLM(answer="At most forty-five hours a week [1].")
    c, _, sample = make(llm=llm)
    res = c.post("/api/ask", json={"question": "How many hours can an employee work in one week?", "document_ids": [sample.id]})
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["found"] and body["answer"].endswith("[1].") and body["sources"][0]["cited"]
    assert body["sources"][0]["title"] == "Employment Act" and body["sources"][0]["page"] == 2


def test_ask_validation_and_unknown_documents():
    c, _, sample = make()
    assert c.post("/api/ask", json={"question": "?", "document_ids": [sample.id]}).status_code == 422
    assert c.post("/api/ask", json={"question": "hello there", "document_ids": []}).status_code == 422
    assert c.post("/api/ask", json={"question": "hello there", "document_ids": ["nope"]}).status_code == 404


def test_ask_daily_limits_per_ip_and_total():
    c, _, sample = make(questions_per_ip_per_day=2, questions_per_day=3)
    q = {"question": "hours in one week", "document_ids": [sample.id]}
    assert [c.post("/api/ask", json=q).status_code for _ in range(3)] == [200, 200, 429]
    other = c.post("/api/ask", json=q, headers={"X-Forwarded-For": "9.9.9.9"})
    assert other.status_code == 200
    assert c.post("/api/ask", json=q, headers={"X-Forwarded-For": "8.8.8.8"}).status_code == 429  # global cap


def test_forged_forwarded_for_does_not_reset_the_limit():
    c, _, sample = make(questions_per_ip_per_day=1)
    q = {"question": "hours in one week", "document_ids": [sample.id]}
    proxy = "203.0.113.7"
    assert c.post("/api/ask", json=q, headers={"X-Forwarded-For": f"1.1.1.1, {proxy}"}).status_code == 200
    assert c.post("/api/ask", json=q, headers={"X-Forwarded-For": f"2.2.2.2, {proxy}"}).status_code == 429


def test_llm_busy_maps_to_503():
    from app.llm import LLMError

    c, _, sample = make(llm=ScriptedLLM(error=LLMError("The AI service is busy.", busy=True)))
    res = c.post("/api/ask", json={"question": "How many hours can an employee work in one week?", "document_ids": [sample.id]})
    # expansion failure is tolerated, the answer call is not
    assert res.status_code == 503 and "busy" in res.json()["error"]


def test_expired_uploads_are_removed():
    c, store, _ = make()
    doc = upload(c, A).json()
    from datetime import datetime, timezone

    assert store.delete_uploads_before(datetime.now(timezone.utc) + timedelta(seconds=1)) == 1
    assert store.get_document(doc["id"]) is None


def test_load_samples_is_idempotent_and_survives_a_bad_source():
    store = MemoryStore()
    pdf = make_pdf([LEAVE_PAGE])
    samples = [Sample("Act", "act.pdf", "https://ok"), Sample("Broken", "b.pdf", "https://broken")]

    def fetch(url):
        if "broken" in url:
            raise OSError("404")
        return pdf

    first = load_samples(store, emb, samples, fetch=fetch)
    second = load_samples(store, emb, samples, fetch=fetch)
    assert [d.title for d in first] == ["Act"] and second[0].id == first[0].id
    assert store.counts()["documents"] == 1


def test_unknown_api_path_is_json_404(tmp_path):
    (tmp_path / "assets").mkdir()
    (tmp_path / "index.html").write_text("<!doctype html><title>t</title>")
    store = MemoryStore()
    app = create_app(Settings(seed_samples=False, web_dir=str(tmp_path)), store, emb, None, background=False)
    c = TestClient(app)
    assert c.get("/api/nope").status_code == 404
    assert c.get("/some/page").text.startswith("<!doctype html>")


def test_bundled_sample_copies_exist_and_are_pdfs():
    from app.ingest import SAMPLES, SAMPLES_DIR

    for sample in SAMPLES:
        assert (SAMPLES_DIR / sample.filename).read_bytes()[:5] == b"%PDF-"
