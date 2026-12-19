from app import rag
from app.embed import HashEmbedder
from app.ingest import ingest
from app.lang import detect
from app.llm import LLMError
from app.store import MemoryStore

from .helpers import HOURS_PAGE, LEAVE_PAGE, MALAY_PAGE, ScriptedLLM, make_pdf

import pytest

emb = HashEmbedder()


@pytest.fixture
def setup():
    store = MemoryStore()
    doc = ingest(store, emb, make_pdf([LEAVE_PAGE, HOURS_PAGE, MALAY_PAGE]), "Employment Act.pdf", sample=True)
    return store, [doc]


@pytest.mark.parametrize("text,expected", [
    ("Berapa hari cuti tahunan untuk pekerja?", "ms"),
    ("Adakah majikan boleh potong gaji?", "ms"),
    ("How many days of annual leave do I get?", "en"),
    ("What is the penalty for this?", "en"),
])
def test_detect_language(text, expected):
    assert detect(text) == expected


def test_answer_keeps_valid_citations_and_drops_made_up_ones(setup):
    store, docs = setup
    llm = ScriptedLLM(answer="Employees work at most forty-five hours a week [1]. See also [9].")
    result = rag.answer("How many hours can an employee work in one week?", docs, store, emb, llm, min_score=0.1)
    assert result.found and result.mode == "llm" and result.language == "en"
    assert "[1]" in result.answer and "[9]" not in result.answer
    assert result.sources[0].cited and result.sources[0].page == 2
    assert not any(s.cited for s in result.sources[1:])


def test_prompt_numbers_sources_with_title_and_page_and_asks_for_language(setup):
    store, docs = setup
    llm = ScriptedLLM(answer="Lapan hari [1].")
    rag.answer("Berapa hari cuti tahunan pekerja?", docs, store, emb, llm, min_score=0.0)
    system, prompt = llm.calls[-1]
    assert "Bahasa Malaysia" in system
    assert "[1] Employment Act, page" in prompt
    assert prompt.rstrip().endswith("Question: Berapa hari cuti tahunan pekerja?")


def test_not_found_reply_becomes_honest_message(setup):
    store, docs = setup
    llm = ScriptedLLM(answer="NOT_FOUND")
    result = rag.answer("How many hours can an employee work in one week?", docs, store, emb, llm, min_score=0.1)
    assert not result.found and "don't answer" in result.answer
    assert result.sources  # closest passages still shown


def test_unrelated_question_skips_the_llm(setup):
    store, docs = setup
    llm = ScriptedLLM(answer="should not be used")
    result = rag.answer("best nasi lemak recipe", docs, store, emb, llm, min_score=0.45)
    assert not result.found and result.mode == "none" and result.sources == []
    assert all(not system.startswith("You are") for system, _ in llm.calls)


def test_without_llm_returns_passages(setup):
    store, docs = setup
    result = rag.answer("hours in one week", docs, store, emb, None, min_score=0.1)
    assert result.found and result.mode == "extractive" and result.sources
    assert result.queries == ["hours in one week"]


def test_query_expansion_adds_both_languages(setup):
    llm = ScriptedLLM(expand="EN: maternity leave entitlement\nMS: cuti bersalin\nnoise line")
    assert rag.expand_queries("berapa lama cuti bersalin", llm) == [
        "berapa lama cuti bersalin", "maternity leave entitlement", "cuti bersalin"]
    llm = ScriptedLLM(expand="EN: annual leave days\nMS: hari cuti tahunan")
    assert rag.expand_queries("annual leave?", llm) == ["annual leave?", "annual leave days", "hari cuti tahunan"]


def test_query_expansion_failure_falls_back_to_question(setup):
    llm = ScriptedLLM(error=LLMError("busy", busy=True))
    assert rag.expand_queries("annual leave?", llm) == ["annual leave?"]


def test_context_includes_neighbouring_chunks_on_same_page():
    store = MemoryStore()
    long_page = " ".join(f"sentence{i} about annual leave rules." for i in range(60))
    doc = ingest(store, emb, make_pdf([long_page, HOURS_PAGE]), "a.pdf", sample=True)
    hit = store.search(emb.embed(["sentence30 about annual leave"])[0], [doc.id], 1)[0]
    ctx = rag.with_context(store, hit)
    assert hit.text in ctx and len(ctx) > len(hit.text)
    assert "forty-five" not in ctx  # never pulls text from another page


def test_normalise_citations_from_other_model_styles():
    from app.rag import normalise_citations

    assert normalise_citations("Yes【1†L1-L3】【4†L3-L5】.") == "Yes[1][4]."
    assert normalise_citations("See [2, 3] and [5†source].") == "See [2][3] and [5]."
    assert normalise_citations("Plain [1] stays.") == "Plain [1] stays."
