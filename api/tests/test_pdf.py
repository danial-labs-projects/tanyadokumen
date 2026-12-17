import pytest

from app.pdf import Page, PdfError, chunk_pages, clean_text, read_pdf

from .helpers import HOURS_PAGE, LEAVE_PAGE, make_pdf


def test_reads_pages_in_order():
    pages = read_pdf(make_pdf([LEAVE_PAGE, HOURS_PAGE]), max_pages=10)
    assert [p.number for p in pages] == [1, 2]
    assert "eight days" in pages[0].text
    assert "forty-five hours" in pages[1].text


def test_rejects_non_pdf():
    with pytest.raises(PdfError, match="not a PDF"):
        read_pdf(b"hello", max_pages=10)


def test_rejects_too_many_pages():
    with pytest.raises(PdfError, match="limit is 1"):
        read_pdf(make_pdf([LEAVE_PAGE, HOURS_PAGE]), max_pages=1)


def test_rejects_pdf_without_text():
    with pytest.raises(PdfError, match="selectable text"):
        read_pdf(make_pdf(["", ""]), max_pages=10)


def test_rejects_broken_pdf():
    with pytest.raises(PdfError):
        read_pdf(b"%PDF-1.4\nnot really", max_pages=10)


def test_clean_text_joins_hyphenated_words_and_spaces():
    assert clean_text("employ-\nment   is\n\n paid \u201cleave\u201d") == 'employment is paid "leave"'


def test_chunks_stay_on_their_page_and_overlap():
    pages = [Page(1, " ".join(f"word{i}" for i in range(200))), Page(2, "short page text that is still kept")]
    chunks = chunk_pages(pages, size=200, overlap=40)
    assert [c.index for c in chunks] == list(range(len(chunks)))
    page1 = [c for c in chunks if c.page == 1]
    assert len(page1) > 3 and all(len(c.text) <= 200 for c in page1)
    assert page1[0].text.split()[-1] in page1[1].text  # overlap carries words forward
    assert chunks[-1].page == 2 and chunks[-1].text.startswith("short page")
