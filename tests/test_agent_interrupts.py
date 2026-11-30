"""真实 LangGraph、SQLite 和 HTTP 接线验收；不访问模型或外部数据库。"""

import asyncio
from typing import Annotated, TypedDict

from httpx import ASGITransport, AsyncClient
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.runtime import Runtime
from langgraph.types import interrupt
import pytest

from app.agent import main_agent
from app.api import server
from app.api.context import get_session_context, get_thread_context
from app.memory.checkpointer import open_checkpointer
from app.memory.state import WorkingMemoryContext
from app.memory.working_memory import WorkingMemory


class DemoState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    working_memory: dict
    answer: object


def context(**updates):
    return WorkingMemoryContext(**{
        "user_id": "interrupt-user", "project_id": "project-a",
        "thread_id": "interrupt-demo", "initial_goal": "保留原始任务目标",
        **updates,
    })


def build(saver, effects):
    async def ask(state, runtime: Runtime[WorkingMemoryContext]):
        answer = interrupt({"question": "请选择目标项目"})
        effects.append({
            "answer": answer,
            "goal": runtime.context.initial_goal,
            "thread": get_thread_context(),
            "directory": get_session_context(),
        })
        return {"answer": answer, "messages": [AIMessage(content="已经继续执行")]}

    graph = StateGraph(DemoState, context_schema=WorkingMemoryContext)
    graph.add_node("model", ask)
    graph.add_edge(START, "model")
    graph.add_edge("model", END)
    return graph.compile(checkpointer=saver)


async def seed(graph):
    ctx = context()
    memory = WorkingMemory(
        **ctx.model_dump(exclude={"initial_goal"}), goal=ctx.initial_goal,
    )
    config = {"configurable": {"thread_id": ctx.thread_id}}
    await graph.ainvoke({
        "messages": [HumanMessage(content="原始用户消息")],
        "working_memory": memory.model_dump(),
    }, config, context=ctx)
    return await graph.aget_state(config)


def payload(snapshot):
    return {
        "checkpoint_id": snapshot.config["configurable"]["checkpoint_id"],
        "interrupt_id": snapshot.interrupts[0].id,
        "value": {"project": "deepsearch"},
    }


@pytest.fixture
def local_api(monkeypatch, tmp_path):
    monkeypatch.setenv("MEMORY_USER_ID", "interrupt-user")
    monkeypatch.setenv("AGENT_REVIEW_TOKEN", "offline-review-token")
    monkeypatch.setattr(main_agent, "project_root_path", tmp_path / "app")
    monkeypatch.setattr(server, "active_tasks", {})
    monkeypatch.setattr(server, "running_tasks", set())
    monkeypatch.setattr(server, "thread_locks", {})
    events = []
    monkeypatch.setattr(main_agent.monitor, "_emit", lambda *args: events.append(args))
    monkeypatch.setattr(server.app.state, "agent", None, raising=False)
    return events


async def drain_tasks():
    tasks = list(server.running_tasks)
    if tasks:
        await asyncio.gather(*tasks)


@pytest.mark.asyncio
async def test_pending_survives_reopen_and_resume_keeps_original_message_and_context(tmp_path, local_api):
    path = tmp_path / "checkpoints.sqlite"
    effects = []
    async with open_checkpointer(path) as saver:
        graph = build(saver, effects)
        before = await seed(graph)
        original_payload = payload(before)
        assert effects == []

    async with open_checkpointer(path) as saver:
        graph = build(saver, effects)
        pending = await main_agent.get_pending_interrupts(agent=graph, context=context())
        assert pending == [{"id": original_payload["interrupt_id"], "value": {"question": "请选择目标项目"}}]
        await main_agent.resume_deep_agent(
            agent=graph, context=context(initial_goal="这个占位目标不应覆盖旧目标"),
            **original_payload,
        )
        after = await graph.aget_state({"configurable": {"thread_id": context().thread_id}})
        assert after.interrupts == ()
        assert after.values["answer"] == original_payload["value"]
        humans = [msg.content for msg in after.values["messages"] if isinstance(msg, HumanMessage)]
        assert humans == ["原始用户消息"]
        assert len(effects) == 1
        assert effects[0]["goal"] == context().initial_goal
        assert effects[0]["thread"] == context().thread_id
        assert effects[0]["directory"].endswith("output/session_interrupt-demo")
        assert get_thread_context() is None
        assert get_session_context() is None
        assert any(event[0] == "task_result" for event in local_api)
        with pytest.raises(ValueError):
            await main_agent.prepare_resume_command(agent=graph, context=context(), **original_payload)


@pytest.mark.asyncio
async def test_pending_blocks_normal_new_message(tmp_path, local_api):
    async with open_checkpointer(tmp_path / "checkpoints.sqlite") as saver:
        effects = []
        graph = build(saver, effects)
        before = await seed(graph)
        await main_agent.run_deep_agent(
            "这条新消息不能绕过中断", context().thread_id,
            agent=graph, project_id=context().project_id,
        )
        after = await graph.aget_state({"configurable": {"thread_id": context().thread_id}})
        assert after.config == before.config
        assert after.values == before.values
        assert effects == []
        assert any(event[0] == "error" and "等待人工" in event[1] for event in local_api)


@pytest.mark.asyncio
async def test_interrupt_event_contains_stable_checkpoint_id(tmp_path, local_api):
    async with open_checkpointer(tmp_path / "checkpoints.sqlite") as saver:
        graph = build(saver, [])
        ctx = context()
        memory = WorkingMemory(**ctx.model_dump(exclude={"initial_goal"}), goal=ctx.initial_goal)
        config = {"configurable": {"thread_id": ctx.thread_id}}
        await main_agent._stream_agent_events(
            agent=graph,
            graph_input={"working_memory": memory.model_dump(), "messages": [HumanMessage(content="开始")]},
            config=config, context=ctx,
        )
        snapshot = await graph.aget_state(config)
        event = next(event for event in local_api if event[0] == "task_interrupted")
        assert event[2]["checkpoint_id"] == payload(snapshot)["checkpoint_id"]
        assert event[2]["interrupts"][0]["id"] == payload(snapshot)["interrupt_id"]
        assert not any(event[0] in {"task_result", "error"} for event in local_api)


@pytest.mark.asyncio
async def test_http_query_resume_and_replay(tmp_path, local_api, monkeypatch):
    effects = []
    async with open_checkpointer(tmp_path / "checkpoints.sqlite") as saver:
        graph = build(saver, effects)
        snapshot = await seed(graph)
        monkeypatch.setattr(server.app.state, "agent", graph)
        async with AsyncClient(transport=ASGITransport(app=server.app), base_url="http://test", headers={"Authorization": "Bearer offline-review-token"}) as client:
            url = "/api/task/interrupt-demo"
            query = {"project_id": "project-a"}
            response = await client.get(url + "/interrupts", params=query)
            assert response.status_code == 200
            assert response.json()["checkpoint_id"] == payload(snapshot)["checkpoint_id"]
            assert response.json()["interrupts"][0]["id"] == payload(snapshot)["interrupt_id"]
            # 并发提交同一个回复，只允许执行一次；另一请求应被忙碌或过期校验拒绝。
            responses = await asyncio.gather(*[
                client.post(url + "/resume", params=query, json=payload(snapshot)) for _ in range(2)
            ])
            assert sorted(response.status_code for response in responses) == [200, 409]
            await drain_tasks()
            assert len(effects) == 1
            replay = await client.post(url + "/resume", params=query, json=payload(snapshot))
            assert replay.status_code == 409
            completed = await client.get(url + "/interrupts", params=query)
            assert completed.json()["interrupts"] == []


@pytest.mark.parametrize("change,expected", [
    ({"checkpoint_id": "old"}, 409),
    ({"interrupt_id": "missing"}, 409),
    ({"checkpoint_id": ""}, 422),
    ({"unexpected": True}, 422),
])
@pytest.mark.asyncio
async def test_http_invalid_resume_never_mutates_checkpoint(change, expected, tmp_path, local_api, monkeypatch):
    effects = []
    async with open_checkpointer(tmp_path / "checkpoints.sqlite") as saver:
        graph = build(saver, effects)
        snapshot = await seed(graph)
        monkeypatch.setattr(server.app.state, "agent", graph)
        async with AsyncClient(transport=ASGITransport(app=server.app), base_url="http://test", headers={"Authorization": "Bearer offline-review-token"}) as client:
            response = await client.post(
                "/api/task/interrupt-demo/resume", params={"project_id": "project-a"},
                json=payload(snapshot) | change,
            )
            assert response.status_code == expected
        after = await graph.aget_state({"configurable": {"thread_id": context().thread_id}})
        assert after.config == snapshot.config
        assert effects == []


@pytest.mark.parametrize("wrong_user", [False, True])
@pytest.mark.asyncio
async def test_http_scope_mismatch_blocks_query_and_resume(wrong_user, tmp_path, local_api, monkeypatch):
    async with open_checkpointer(tmp_path / "checkpoints.sqlite") as saver:
        effects = []
        graph = build(saver, effects)
        snapshot = await seed(graph)
        monkeypatch.setattr(server.app.state, "agent", graph)
        if wrong_user:
            monkeypatch.setenv("MEMORY_USER_ID", "another-user")
        query = {"project_id": "project-a" if wrong_user else "other-project"}
        async with AsyncClient(transport=ASGITransport(app=server.app), base_url="http://test", headers={"Authorization": "Bearer offline-review-token"}) as client:
            assert (await client.get("/api/task/interrupt-demo/interrupts", params=query)).status_code == 403
            assert (await client.post("/api/task/interrupt-demo/resume", params=query, json=payload(snapshot))).status_code == 403
        assert effects == []


@pytest.mark.asyncio
async def test_query_unknown_thread_and_unavailable_agent(tmp_path, local_api, monkeypatch):
    async with open_checkpointer(tmp_path / "checkpoints.sqlite") as saver:
        graph = build(saver, [])
        async with AsyncClient(transport=ASGITransport(app=server.app), base_url="http://test", headers={"Authorization": "Bearer offline-review-token"}) as client:
            assert (await client.get("/api/task/missing/interrupts")).status_code == 503
            monkeypatch.setattr(server.app.state, "agent", graph)
            assert (await client.get("/api/task/missing/interrupts")).status_code == 404


@pytest.mark.asyncio
async def test_resume_waits_for_same_thread_lock(tmp_path, local_api, monkeypatch):
    async with open_checkpointer(tmp_path / "checkpoints.sqlite") as saver:
        effects = []
        graph = build(saver, effects)
        snapshot = await seed(graph)
        request = server.ResumeRequest(**payload(snapshot))
        async with server._thread_lock(context().thread_id):
            task = asyncio.create_task(server._resume_with_lock(graph, context(), request))
            try:
                await asyncio.sleep(0)
                assert not task.done()
                assert effects == []
            except BaseException:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
                raise
        await task
        assert len(effects) == 1



@pytest.mark.parametrize("route", ["interrupts", "resume"])
@pytest.mark.parametrize("configured,authorization,status", [
    (None, None, 503),
    ("", "Bearer offline-review-token", 503),
    ("offline-review-token", None, 401),
    ("offline-review-token", "Bearer", 401),
    ("offline-review-token", "Basic unrelated", 401),
    ("offline-review-token", "Bearer wrong-token", 401),
    ("offline-review-token", "Bearer offline-review-token extra", 401),
])
@pytest.mark.asyncio
async def test_reviewer_guard_rejects_before_checkpoint_access(
    route, configured, authorization, status, local_api, monkeypatch,
):
    if configured is None:
        monkeypatch.delenv("AGENT_REVIEW_TOKEN", raising=False)
    else:
        monkeypatch.setenv("AGENT_REVIEW_TOKEN", configured)

    async def forbidden_read(*args, **kwargs):
        pytest.fail("未授权请求不应读取检查点")

    monkeypatch.setattr(server, "_owned_snapshot", forbidden_read)
    monkeypatch.setattr(server.app.state, "agent", object())
    headers = {"Authorization": authorization} if authorization is not None else {}
    async with AsyncClient(transport=ASGITransport(app=server.app), base_url="http://test") as client:
        url = f"/api/task/interrupt-demo/{route}"
        if route == "interrupts":
            response = await client.get(url, headers=headers)
        else:
            response = await client.post(url, headers=headers, json={
                "checkpoint_id": "cp-1", "interrupt_id": "i-1", "value": {"project": "deepsearch"},
            })
    assert response.status_code == status
    if status == 401:
        assert response.headers["WWW-Authenticate"] == "Bearer"
    assert not server.active_tasks
    assert not server.running_tasks
