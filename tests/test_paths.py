from pathlib import Path

import pytest

from app.utils.path_utils import resolve_path, resolve_session_path


def test_resolve_session_path_inside(tmp_path):
    session = tmp_path / "session_1"
    session.mkdir()
    result = resolve_session_path("a.txt", str(session))
    assert result == (session / "a.txt").resolve()


def test_resolve_session_path_rejects_traversal(tmp_path):
    session = tmp_path / "session_1"
    session.mkdir()
    with pytest.raises(ValueError):
        resolve_session_path("../secret.txt", str(session))


def test_resolve_session_path_rejects_absolute_outside(tmp_path):
    session = tmp_path / "session_1"
    session.mkdir()
    with pytest.raises(ValueError):
        resolve_session_path("/etc/passwd", str(session))


def test_updated_prefix_resolves_under_app_root():
    result = Path(resolve_path("updated/session_1/a.txt"))
    assert result.parts[-3:] == ("updated", "session_1", "a.txt")
