import re
from pathlib import Path

ALLOWED_UPLOAD_EXTENSIONS = {
    ".pdf", ".docx", ".xlsx", ".xls",
    ".md", ".txt", ".csv",
}
MAX_UPLOAD_BYTES = 20 * 1024 * 1024


def sanitize_upload_name(filename: str | None) -> str:
    name = Path(filename or "").name
    if not name or name.startswith("."):
        raise ValueError("非法文件名")
    if Path(name).suffix.lower() not in ALLOWED_UPLOAD_EXTENSIONS:
        raise ValueError(f"不支持的文件类型: {Path(name).suffix}")
    return name


def assert_allowed_upload(name: str, size: int) -> None:
    if size > MAX_UPLOAD_BYTES:
        raise ValueError(f"文件过大: {size} > {MAX_UPLOAD_BYTES}")


_THREAD_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def validate_thread_id(thread_id: str) -> str:
    if not _THREAD_ID_RE.fullmatch(thread_id):
        raise ValueError("非法 thread_id")
    return thread_id
