from dataclasses import dataclass


@dataclass(frozen=True)
class PdfPage:
    doc_id: str
    source_file: str
    page: int
    text: str
    domain: str


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    source_file: str
    page: int
    domain: str
    chunk_index: int
    text: str


@dataclass(frozen=True)
class RetrievedChunk:
    chunk: Chunk
    score: float
    retrieval: str
