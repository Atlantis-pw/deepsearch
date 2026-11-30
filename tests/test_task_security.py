from fastapi.testclient import TestClient

from app.api import server


def test_task_rejects_unsafe_thread_id():
    client = TestClient(server.app)
    response = client.post(
        "/api/task",
        json={"query": "x", "thread_id": "../../x"},
    )
    assert response.status_code == 400
