"""PDF 与 Markdown 语料加载。

领域标签只取父目录名，不在代码里写死任何行业。
"""

from pathlib import Path

from pypdf import PdfReader

from app.rag.ids import make_doc_id
from app.rag.models import PdfPage


def infer_domain(pdf_path: Path, pdf_dir: Path, default: str = "general") -> str:
    if pdf_path.parent == pdf_dir:
        return default
    return pdf_path.parent.name


def load_pdf_pages(pdf_dir: Path, default_domain: str = "general") -> list[PdfPage]:
    pdf_dir = Path(pdf_dir)
    pages: list[PdfPage] = []

    for pdf_path in sorted(pdf_dir.rglob("*.pdf")):
        source_file = pdf_path.relative_to(pdf_dir).as_posix()
        doc_id = make_doc_id(source_type="pdf", source_ref=source_file)
        reader = PdfReader(str(pdf_path))
        domain = infer_domain(pdf_path, pdf_dir, default_domain)
        for page_number, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if not text:
                continue
            pages.append(
                PdfPage(
                    doc_id=doc_id,
                    source_file=source_file,
                    page=page_number,
                    text=text,
                    domain=domain,
                )
            )
    return pages


def load_markdown_pages(
    markdown_dir: Path,
    *,
    source_root: Path | None = None,
    default_domain: str = "general",
) -> list[PdfPage]:
    """Adapt Markdown files to the current page/chunk pipeline.

    Each Markdown document is one logical page numbered 1, not a physical PDF
    page. source_root keeps source references stable when loading a subfolder.
    """
    markdown_dir = Path(markdown_dir).resolve()
    if not markdown_dir.is_dir():
        raise FileNotFoundError(f"Markdown 语料目录不存在：{markdown_dir}")
    root = Path(source_root).resolve() if source_root is not None else markdown_dir
    markdown_dir.relative_to(root)
    pages: list[PdfPage] = []
    for path in sorted(markdown_dir.rglob("*.md")):
        text = path.read_text(encoding="utf-8").strip()
        if not text:
            continue
        source_file = path.relative_to(root).as_posix()
        pages.append(PdfPage(
            doc_id=make_doc_id("markdown", source_file),
            source_file=source_file,
            page=1,
            text=text,
            domain=infer_domain(path, root, default_domain),
        ))
    return pages
