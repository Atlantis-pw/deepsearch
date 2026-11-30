"""工作台只读快照：使用真实 LangGraph 检查点，不访问外部服务。"""

import asyncio
from typing import Annotated, TypedDict

from httpx import ASGITransport, AsyncClient
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import interrupt
import pytest

from app.api import server


class WorkspaceState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    working_memory: dict
    files: dict
    todos: list
    pause: bool


@pytest.fixture
async def workspace_api(monkeypatch, tmp_path):
    async def respond(state):
        if state.get("pause"):
            interrupt({"private_pending_arguments": "只允许审核接口读取"})
        return {"messages": [AIMessage(content="已经完成研究")]}

    builder = StateGraph(WorkspaceState)
    builder.add_node("respond", respond)
    builder.add_edge(START, "respond")
    builder.add_edge("respond", END)
    graph = builder.compile(checkpointer=InMemorySaver())
    monkeypatch.setenv("MEMORY_USER_ID", "workspace-user")
    monkeypatch.setattr(server.app.state, "agent", graph, raising=False)
    monkeypatch.setattr(server, "active_tasks", {})
    monkeypatch.setattr(server, "thread_locks", {})
    monkeypatch.setattr(server, "output_dir", tmp_path)
    async with AsyncClient(transport=ASGITransport(app=server.app), base_url="http://test") as client:
        yield graph, client, tmp_path


async def seed(graph, *, content="## 当前进度\n已完成检索", pause=False):
    await graph.ainvoke({
        "messages": [HumanMessage(content="包含内部运行环境的用户消息，不应由此接口返回")],
        "working_memory": {
            "user_id": "workspace-user", "project_id": "project-a", "thread_id": "workspace-demo",
            "goal": "研究项目", "summary": "已检索", "constraints": ["附上引用"],
            "open_questions": [], "evidence_refs": ["doc-1"],
        },
        "files": {"/progress.md": {"content": content}, "/private.txt": {"content": "不可泄露"}},
        "todos": [{"content": "检索资料", "status": "completed"}],
        "pause": pause,
    }, {"configurable": {"thread_id": "workspace-demo"}})


@pytest.mark.asyncio
@pytest.mark.parametrize("content", ["## 当前进度\n已完成检索", ["## 当前进度", "已完成检索"]])
async def test_state_restores_note_memory_answer_without_raw_messages(workspace_api, content):
    graph, client, directory = workspace_api
    await seed(graph, content=content)
    (directory / "session_workspace-demo").mkdir()
    response = await client.get("/api/task/workspace-demo/state", params={"project_id": "project-a"})
    assert response.status_code == 200
    state = response.json()
    assert state["status"] == "completed"
    assert state["answer"] == "已经完成研究"
    assert state["progress_note"] == "## 当前进度\n已完成检索"
    assert state["working_memory"]["constraints"] == ["附上引用"]
    assert "user_id" not in state["working_memory"]
    assert state["todos"] == [{"content": "检索资料", "status": "completed"}]
    assert state["session_path"] == str(directory / "session_workspace-demo")
    assert state["checkpoint_id"]
    assert "messages" not in state and "files" not in state
    assert "内部运行环境" not in response.text and "不可泄露" not in response.text


@pytest.mark.asyncio
async def test_state_review_hides_pending_arguments(workspace_api):
    graph, client, _ = workspace_api
    await seed(graph, pause=True)
    response = await client.get("/api/task/workspace-demo/state", params={"project_id": "project-a"})
    assert response.json()["status"] == "review"
    assert response.json()["answer"] is None
    assert "private_pending_arguments" not in response.text
    assert "interrupts" not in response.json()


@pytest.mark.asyncio
async def test_state_rejects_wrong_scope_and_missing_thread(workspace_api):
    graph, client, _ = workspace_api
    await seed(graph)
    assert (await client.get("/api/task/workspace-demo/state", params={"project_id": "other"})).status_code == 403
    assert (await client.get("/api/task/missing/state")).status_code == 404


@pytest.mark.asyncio
async def test_state_does_not_reuse_previous_answer(workspace_api):
    graph, client, _ = workspace_api
    await seed(graph)
    await graph.aupdate_state({"configurable": {"thread_id": "workspace-demo"}}, {"messages": [HumanMessage(content="下一轮任务")]})
    state = (await client.get("/api/task/workspace-demo/state", params={"project_id": "project-a"})).json()
    assert state["answer"] is None
    assert state["status"] == "idle"


@pytest.mark.asyncio
async def test_state_busy_and_unavailable(workspace_api, monkeypatch):
    _, client, _ = workspace_api
    task = asyncio.create_task(asyncio.Event().wait())
    server.active_tasks["workspace-demo"] = task
    try:
        assert (await client.get("/api/task/workspace-demo/state")).status_code == 409
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    monkeypatch.setattr(server.app.state, "agent", None)
    assert (await client.get("/api/task/workspace-demo/state")).status_code == 503
