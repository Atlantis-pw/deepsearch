from pathlib import Path

from reportlab.pdfgen import canvas

from app.rag.chunking import chunk_pages
from app.rag.corpus import load_pdf_pages
from app.rag.models import PdfPage


def _make_pdf(path: Path, text: str = "hello rag world") -> None:
    pdf = canvas.Canvas(str(path))
    pdf.drawString(100, 750, text)
    pdf.showPage()
    pdf.save()


def test_load_pdf_pages(tmp_path):
    _make_pdf(tmp_path / "sample.pdf")

    pages = load_pdf_pages(tmp_path)
    assert len(pages) == 1
    assert pages[0].source_file == "sample.pdf"
    assert pages[0].page == 1
    assert "hello rag world" in pages[0].text


def test_load_pdf_pages_uses_parent_as_domain(tmp_path):
    domain_dir = tmp_path / "domain_x"
    domain_dir.mkdir()
    _make_pdf(domain_dir / "a.pdf")

    pages = load_pdf_pages(tmp_path)
    assert len(pages) == 1
    assert pages[0].domain == "domain_x"


def test_chunk_pages_keeps_source_and_page():
    text = "第一段内容。" * 200
    pages = [PdfPage(
        doc_id="doc_a", source_file="a.pdf", page=3,
        text=text, domain="domain_x",
    )]

    chunks = chunk_pages(pages, chunk_size=100, overlap=10)

    assert len(chunks) > 1
    assert all(chunk.source_file == "a.pdf" for chunk in chunks)
    assert all(chunk.page == 3 for chunk in chunks)
    assert all(chunk.domain == "domain_x" for chunk in chunks)
    assert all(chunk.doc_id == "doc_a" for chunk in chunks)
    assert len({chunk.chunk_id for chunk in chunks}) == len(chunks)
    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))
    assert all(len(chunk.text) <= 120 for chunk in chunks)


def test_same_named_sources_have_distinct_ids(tmp_path):
    for domain in ("domain_a", "domain_b"):
        directory = tmp_path / domain
        directory.mkdir()
        _make_pdf(directory / "report.pdf", "identical document text for chunking")

    pages = load_pdf_pages(tmp_path)
    assert {page.source_file for page in pages} == {
        "domain_a/report.pdf", "domain_b/report.pdf",
    }
    assert len({page.doc_id for page in pages}) == 2
    chunks = chunk_pages(pages)
    assert len(chunks) == 2
    assert len({chunk.chunk_id for chunk in chunks}) == 2


def test_ids_survive_corpus_relocation(tmp_path):
    results = []
    for root_name in ("checkout_a", "checkout_b"):
        root = tmp_path / root_name
        directory = root / "domain_a"
        directory.mkdir(parents=True)
        _make_pdf(directory / "report.pdf", "stable text across project checkouts")
        pages = load_pdf_pages(root)
        results.append((pages, chunk_pages(pages)))

    assert results[0] == results[1]


def test_content_change_preserves_doc_id_and_changes_chunk_id(tmp_path):
    path = tmp_path / "report.pdf"
    _make_pdf(path, "original report content for chunking")
    before = chunk_pages(load_pdf_pages(tmp_path))
    _make_pdf(path, "updated report content for chunking")
    after = chunk_pages(load_pdf_pages(tmp_path))

    assert len(before) == len(after) == 1
    assert before[0].doc_id == after[0].doc_id
    assert before[0].chunk_id != after[0].chunk_id
