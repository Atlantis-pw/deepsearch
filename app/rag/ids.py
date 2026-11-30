import hashlib
import json


def make_doc_id(
    source_type: str,
    source_ref: str,
) -> str:
    """Return a stable ID for one source document."""
    clean_source_type = source_type.strip().lower()
    clean_source_ref = source_ref.strip().replace("\\", "/")
    payload = json.dumps(
        [clean_source_type, clean_source_ref],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def make_chunk_id(
    *,
    doc_id: str,
    page: int,
    chunk_index: int,
    text: str,
) -> str:
    """Return a stable ID for an exact chunk version."""
    payload = json.dumps(
        [doc_id, page, chunk_index, text],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
