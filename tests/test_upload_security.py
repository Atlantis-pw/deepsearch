from pathlib import Path

from fastapi.testclient import TestClient

from app.api import server


def test_upload_sanitizes_traversal(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "updated_dir", tmp_path)
    client = TestClient(server.app)
    response = client.post(
        "/api/upload",
        files={"files": ("../evil.txt", b"hello")},
        data={"thread_id": "t1"},
    )
    assert response.status_code == 200
    assert response.json()["files"] == ["evil.txt"]
    assert (tmp_path / "session_t1" / "evil.txt").exists()
    assert not (tmp_path.parent / "evil.txt").exists()


def test_upload_rejects_unknown_extension(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "updated_dir", tmp_path)
    client = TestClient(server.app)
    response = client.post(
        "/api/upload",
        files={"files": ("run.exe", b"x")},
        data={"thread_id": "t1"},
    )
    assert response.status_code == 400


def test_upload_rejects_oversized_file(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "updated_dir", tmp_path)
    monkeypatch.setattr(server, "MAX_UPLOAD_BYTES", 5)
    client = TestClient(server.app)
    response = client.post(
        "/api/upload",
        files={"files": ("a.txt", b"1234567890")},
        data={"thread_id": "t1"},
    )
    assert response.status_code == 413


def test_upload_rejects_unsafe_thread_id(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "updated_dir", tmp_path)
    client = TestClient(server.app)
    response = client.post(
        "/api/upload",
        files={"files": ("a.txt", b"x")},
        data={"thread_id": "../../x"},
    )
    assert response.status_code == 400
