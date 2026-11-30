"""文本分块。

中文优先按段落/句号切分；先用字符数控制长度，后续再按 tokenizer 校准。
"""

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.rag.ids import make_chunk_id
from app.rag.models import Chunk, PdfPage


def chunk_pages(
    pages: list[PdfPage],
    chunk_size: int = 800,
    overlap: int = 100,
) -> list[Chunk]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", "。", "！", "？", "；", " ", ""],
    )

    chunks: list[Chunk] = []
    for page in pages:
        for index, text in enumerate(splitter.split_text(page.text)):
            text = text.strip()
            if len(text) < 20:
                continue
            chunks.append(
                Chunk(
                    chunk_id=make_chunk_id(
                        doc_id=page.doc_id,
                        page=page.page,
                        chunk_index=index,
                        text=text,
                    ),
                    doc_id=page.doc_id,
                    source_file=page.source_file,
                    page=page.page,
                    domain=page.domain,
                    chunk_index=index,
                    text=text,
                )
            )
    return chunks
