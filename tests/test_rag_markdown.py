from app.rag.chunking import chunk_pages
from app.rag.corpus import load_markdown_pages


def test_markdown_relative_source_identity_and_empty_files(tmp_path):
    corpus = tmp_path / "knowledge" / "tech"
    corpus.mkdir(parents=True)
    (corpus / "guide.md").write_text("# 使用说明\n\n" + "正文内容。" * 30, encoding="utf-8")
    (corpus / "empty.md").write_text(" \n ", encoding="utf-8")
    pages = load_markdown_pages(corpus, source_root=tmp_path / "knowledge")
    assert len(pages) == 1
    assert pages[0].source_file == "tech/guide.md"
    assert pages[0].domain == "tech"
    assert pages[0].page == 1
    assert all(chunk.doc_id == pages[0].doc_id for chunk in chunk_pages(pages))


def test_markdown_same_content_in_other_root_has_same_id(tmp_path):
    results = []
    for name in ("one", "two"):
        folder = tmp_path / name
        folder.mkdir()
        (folder / "guide.md").write_text("相同的 Markdown 文本。" * 10, encoding="utf-8")
        results.append(chunk_pages(load_markdown_pages(folder)))
    assert results[0] == results[1]
