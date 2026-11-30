"""Adapters for passage-level retrieval datasets; no splitting or embedding here."""

import json
from pathlib import Path

from app.rag.models import Chunk


def load_passage_chunks(path: Path, *, domain: str) -> list[Chunk]:
    """Map corpus JSONL {id, text, title} to Chunk, retaining official IDs.

    A passage is already an evaluation unit. page=1 and chunk_index=0 are
    compatibility fields, not physical page/split positions. Title is retained
    in the dataset but is not prepended to the text used for retrieval.
    """
    chunks = []
    seen = set()
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        passage_id = str(row['id'])
        if not passage_id or passage_id in seen or not row['text'].strip():
            raise ValueError(f"Invalid/duplicate passage: {passage_id}")
        seen.add(passage_id)
        chunks.append(Chunk(
            chunk_id=passage_id, doc_id=passage_id,
            source_file=f"{domain}/passage/{passage_id}",
            page=1, domain=domain, chunk_index=0, text=row['text'],
        ))
    return chunks
