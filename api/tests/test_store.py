from datetime import date, datetime, timedelta, timezone

import numpy as np

from app.embed import HashEmbedder
from app.ingest import ingest
from app.store import Document, new_id

from .helpers import HOURS_PAGE, LEAVE_PAGE, MALAY_PAGE, make_pdf

emb = HashEmbedder()


def add(store, pages, owner=None, sample=False, created_at=None):
    doc = ingest(store, emb, make_pdf(pages), "Doc.pdf", owner=owner, sample=sample)
    if created_at:
        # re-add with an old timestamp
        store.delete_document(doc.id)
        old = Document(**{**doc.__dict__, "id": new_id(), "created_at": created_at})
        from app.pdf import chunk_pages, read_pdf

        chunks = chunk_pages(read_pdf(make_pdf(pages), 10))
        store.add_document(old, chunks, emb.embed([c.text for c in chunks]))
        return old
    return doc


def test_search_ranks_the_matching_chunk_first(store):
    doc = add(store, [LEAVE_PAGE, HOURS_PAGE], sample=True)
    hits = store.search(emb.embed(["how many hours in one week"])[0], [doc.id], 3)
    assert hits[0].page == 2
    assert hits == sorted(hits, key=lambda h: -h.score)
    assert 0 < hits[0].score <= 1.0001


def test_search_only_looks_in_chosen_documents(store):
    a = add(store, [LEAVE_PAGE], sample=True)
    b = add(store, [HOURS_PAGE], sample=True)
    hits = store.search(emb.embed(["hours in one week"])[0], [a.id], 5)
    assert hits and {h.doc_id for h in hits} == {a.id}
    assert store.search(emb.embed(["x"])[0], [], 5) == []
    assert b.id != a.id


def test_visibility_samples_for_all_uploads_for_owner(store):
    sample = add(store, [LEAVE_PAGE], sample=True)
    mine = add(store, [HOURS_PAGE], owner="session-aaaaaaaaaaaaaaaa")
    add(store, [MALAY_PAGE], owner="session-bbbbbbbbbbbbbbbb")
    assert [d.id for d in store.visible_documents(None)] == [sample.id]
    assert [d.id for d in store.visible_documents("session-aaaaaaaaaaaaaaaa")] == [sample.id, mine.id]
    assert store.count_owned("session-aaaaaaaaaaaaaaaa") == 1


def test_find_sample_by_hash_and_get(store):
    doc = add(store, [LEAVE_PAGE], sample=True)
    assert store.find_sample(doc.sha256).id == doc.id
    assert store.get_document(doc.id).title == "Doc"
    assert store.get_document(new_id()) is None
    assert store.get_document("not-a-uuid") is None


def test_delete_cascades_and_expiry_keeps_samples(store):
    now = datetime.now(timezone.utc)
    sample = add(store, [LEAVE_PAGE], sample=True, created_at=now - timedelta(days=30))
    old = add(store, [HOURS_PAGE], owner="session-aaaaaaaaaaaaaaaa", created_at=now - timedelta(hours=30))
    fresh = add(store, [MALAY_PAGE], owner="session-aaaaaaaaaaaaaaaa")
    assert store.delete_uploads_before(now - timedelta(hours=24)) == 1
    assert store.get_document(old.id) is None
    assert store.get_document(sample.id) and store.get_document(fresh.id)
    store.delete_document(fresh.id)
    assert store.search(emb.embed(["data peribadi"])[0], [fresh.id], 3) == []


def test_chunk_texts_returns_neighbours(store):
    doc = add(store, [LEAVE_PAGE + " " + LEAVE_PAGE + " " + LEAVE_PAGE], sample=True)
    got = store.chunk_texts(doc.id, [0, 1, 99])
    assert set(got) == {0, 1} and got[0][0] == 1


def test_usage_counter_is_per_key_and_day(store):
    d1, d2 = date(2026, 12, 18), date(2026, 12, 19)
    assert [store.bump_usage("ask:1.2.3.4", d1) for _ in range(3)] == [1, 2, 3]
    assert store.bump_usage("ask:1.2.3.4", d2) == 1
    assert store.bump_usage("ask:5.6.7.8", d1) == 1


def test_counts(store):
    add(store, [LEAVE_PAGE, HOURS_PAGE], sample=True)
    c = store.counts()
    assert c["documents"] == 1 and c["chunks"] >= 2
