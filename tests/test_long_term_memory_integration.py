"""使用真实 Agent 工厂和本地模型验证长期记忆接线，不访问外部服务。"""

import asyncio
from contextlib import asynccontextmanager
from copy import deepcopy
import json

import pytest
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from pydantic import Field

from app.memory.checkpointer import open_checkpointer
from app.memory.runtime import open_memory_store
from app.memory.state import WorkingMemoryContext
from app.agent.main_agent import prepare_resume_command


class LocalEmbedder(Embeddings):
    dim = 3
    closed = False

    def embed_documents(self, texts):
        return [[float("中文" in text), float("Redis" in text), 0.01] for text in texts]

    def embed_query(self, text):
        return self.embed_documents([text])[0]

    async def aclose(self):
        self.closed = True


class RecordingModel(FakeMessagesListChatModel):
    seen: list = Field(default_factory=list)
    bound_names: list = Field(default_factory=list)

    def bind_tools(self, tools, **kwargs):
        self.bound_names.extend(getattr(tool, "name", "") for tool in tools)
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.seen.append(deepcopy(messages))
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        return self._generate(messages, stop=stop, **kwargs)


def tool_call(name, scope, **args):
    return {"name": name, "args": {"scope": scope, **args}, "id": scope, "type": "tool_call"}


@pytest.mark.asyncio
async def test_factory_graph_shares_memory_across_threads_and_isolates_scopes(tmp_path, monkeypatch):
    from app.agent import factory
    from app.memory import runtime

    embedder = LocalEmbedder()
    monkeypatch.setattr(runtime, "DashScopeEmbedder", lambda **kwargs: embedder)
    async with open_checkpointer(tmp_path / "state.sqlite") as saver, open_memory_store(backend="memory") as store:
        async def invoke(thread, user="u1", project="p1", save=False):
            if save:
                calls = [tool_call("remember_memory", "user", content="代码注释使用中文", kind="preference"),
                         tool_call("remember_memory", "project", content="本项目采用Redis", kind="decision")]
            else:
                calls = [tool_call("recall_memories", "user", query="中文"),
                         tool_call("recall_memories", "project", query="Redis")]
            model = RecordingModel(responses=[AIMessage(content="", tool_calls=calls), AIMessage(content="完成")])
            monkeypatch.setattr(factory, "model", model)
            graph = factory.create_main_agent(saver, store=store)
            context = WorkingMemoryContext(user_id=user, project_id=project, thread_id=thread, initial_goal="验证记忆")
            result = await graph.ainvoke({"messages": [HumanMessage(content=thread)]},
                {"configurable": {"thread_id": thread}}, context=context)
            assert {"remember_memory", "recall_memories"}.issubset(set(model.bound_names))
            messages = {message.tool_call_id: message for message in result["messages"] if isinstance(message, ToolMessage)}
            assert all(message.status == "success" for message in messages.values())
            return messages, result, model

        saved, _, _ = await invoke("chat-A", save=True)
        assert all("保存成功" in message.content for message in saved.values())
        recalled, result, model = await invoke("chat-B")
        general = json.loads(recalled["user"].content)
        project = json.loads(recalled["project"].content)
        assert general[0]["content"] == "代码注释使用中文" and general[0]["project_id"] is None
        assert project[0]["content"] == "本项目采用Redis" and project[0]["project_id"] == "p1"
        assert general[0]["source_thread_id"] == project[0]["source_thread_id"] == "chat-A"
        assert result["working_memory"]["thread_id"] == "chat-B"
        assert not any(isinstance(message, HumanMessage) and message.content == "chat-A" for message in result["messages"])
        assert any(isinstance(message, ToolMessage) and "代码注释使用中文" in message.content for message in model.seen[-1])
        other_project, _, _ = await invoke("chat-C", project="p2")
        assert json.loads(other_project["user"].content)[0]["memory_id"] == general[0]["memory_id"]
        assert other_project["project"].content == "未找到相关记忆。"
        other_user, _, _ = await invoke("chat-D", user="u2")
        assert all(message.content == "未找到相关记忆。" for message in other_user.values())
        assert not embedder.closed
    assert embedder.closed


@pytest.mark.asyncio
async def test_store_closes_embedder_when_caller_fails(monkeypatch):
    from app.memory import runtime
    embedder = LocalEmbedder()
    monkeypatch.setattr(runtime, "DashScopeEmbedder", lambda **kwargs: embedder)
    with pytest.raises(RuntimeError, match="模拟异常"):
        async with open_memory_store(backend="memory"):
            raise RuntimeError("模拟异常")
    assert embedder.closed


@pytest.mark.asyncio
async def test_server_waits_for_tasks_before_closing_shared_resources(monkeypatch):
    from app.api import server
    events = []
    # 本测试只验证资源顺序，不向全局监控器登记测试事件循环。
    monkeypatch.setattr(server.manager, "set_loop", lambda loop: None)
    saver, store, agent = object(), object(), object()

    @asynccontextmanager
    async def checkpoint_context():
        yield saver
        events.append("检查点关闭")

    @asynccontextmanager
    async def store_context():
        yield store
        events.append("Store关闭")

    def create_agent(checkpointer, *, store):
        assert checkpointer is saver
        assert store is expected_store
        return agent

    expected_store = store
    monkeypatch.setattr(server, "open_checkpointer", checkpoint_context)
    monkeypatch.setattr(server, "open_memory_store", store_context)
    monkeypatch.setattr(server, "create_main_agent", create_agent)
    monkeypatch.setattr(server, "active_tasks", {})
    monkeypatch.setattr(server, "running_tasks", set())
    started = asyncio.Event()

    async def pending_task():
        try:
            started.set()
            await asyncio.Event().wait()
        finally:
            events.append("任务退出")

    async with server.lifespan(server.app):
        assert server.app.state.agent is agent
        task = asyncio.create_task(pending_task())
        server.running_tasks.add(task)
        await started.wait()
    assert task.cancelled()
    assert events == ["任务退出", "Store关闭", "检查点关闭"]
    assert server.app.state.agent is None
    assert not server.running_tasks


@pytest.mark.asyncio
async def test_postgres_runtime_initializes_store_and_closes_resources(monkeypatch):
    from app.memory import runtime
    events = []

    class Embedder(LocalEmbedder):
        async def aclose(self):
            events.append("向量客户端关闭")

    class Store:
        async def setup(self):
            events.append("数据库初始化")

    store = Store()

    class PostgresFactory:
        @staticmethod
        @asynccontextmanager
        async def from_conn_string(url, **kwargs):
            assert url == "postgresql://test"
            assert kwargs["index"]["dims"] == 3
            assert kwargs["index"]["fields"] == ["content"]
            assert kwargs["index"]["distance_type"] == "cosine"
            assert kwargs["pool_config"]["max_size"] == 5
            try:
                yield store
            finally:
                events.append("数据库连接关闭")

    monkeypatch.setattr(runtime, "DashScopeEmbedder", lambda **kwargs: Embedder())
    monkeypatch.setattr(runtime, "AsyncPostgresStore", PostgresFactory)
    async with open_memory_store(backend="postgres", database_url="postgresql://test") as actual:
        assert actual is store
        assert events == ["数据库初始化"]
    assert events == ["数据库初始化", "数据库连接关闭", "向量客户端关闭"]


@pytest.mark.asyncio
async def test_postgres_missing_url_does_not_fall_back_to_memory():
    with pytest.raises(ValueError, match="MEMORY_DATABASE_URL"):
        async with open_memory_store(backend="postgres", database_url=" "):
            pytest.fail("缺少连接串时不应进入上下文")


@pytest.mark.asyncio
@pytest.mark.parametrize(("case", "user", "project", "scope", "content", "expected_status"), [
    ("success", "u1", "p1", "project", "英文注释", "success"),
    ("wrong-user", "u2", "p1", "project", "英文注释", "error"),
    ("wrong-project", "u1", "p2", "project", "英文注释", "error"),
    ("wrong-scope", "u1", "p1", "user", "英文注释", "error"),
    ("invalid-content", "u1", "p1", "project", " ", "error"),
    ("missing", "u1", "p1", "project", "英文注释", "error"),
])
async def test_revise_tool_runtime_and_feedback_in_real_graph(
    tmp_path, monkeypatch, case, user, project, scope, content, expected_status,
):
    from app.agent import factory
    from app.memory import runtime
    from app.memory.models import MemoryItem
    from app.memory.store import get_memory, save_memory
    from app.tools.long_term_memory_tools import revise_memory

    monkeypatch.setattr(runtime, "DashScopeEmbedder", lambda **kwargs: LocalEmbedder())
    original = MemoryItem(user_id="u1", project_id="p1", kind="preference",
                          content="中文注释", source_thread_id="source-A")
    target = "missing-id" if case == "missing" else original.memory_id
    model = RecordingModel(responses=[
        AIMessage(content="", tool_calls=[{"name": "revise_memory", "args": {
            "memory_id": target, "new_content": content, "scope": scope,
        }, "id": "revise-call", "type": "tool_call"}]),
        AIMessage(content="已收到工具反馈"),
    ])
    monkeypatch.setattr(factory, "model", model)
    config = {"configurable": {"thread_id": "revise-thread"}}
    context = WorkingMemoryContext(user_id=user, project_id=project,
        thread_id="revise-thread", initial_goal="用户明确要求更新指定记忆")
    async with open_checkpointer(tmp_path / "revise.sqlite") as saver, open_memory_store(backend="memory") as store:
        await save_memory(store, original)
        graph = factory.create_main_agent(saver, store=store)
        result = await graph.ainvoke({"messages": [HumanMessage(content="请将指定记忆更新为新正文")]},
                                     config, context=context)
        pending = await graph.aget_state(config)
        assert len(pending.interrupts) == 1
        assert await get_memory(store, "u1", original.memory_id, "p1") == original
        assert not any(isinstance(message, ToolMessage) and message.tool_call_id == "revise-call"
                       for message in result["messages"])
        command = await prepare_resume_command(
            agent=graph, context=context,
            checkpoint_id=pending.config["configurable"]["checkpoint_id"],
            interrupt_id=pending.interrupts[0].id,
            value={"decisions": [{"type": "approve"}]},
        )
        result = await graph.ainvoke(command, config, context=context)
        assert "revise_memory" in model.bound_names
        feedback = next(message for message in result["messages"]
                        if isinstance(message, ToolMessage) and message.tool_call_id == "revise-call")
        assert feedback.status == expected_status
        assert any(isinstance(message, ToolMessage) and message.tool_call_id == "revise-call"
                   and message.status == expected_status for message in model.seen[-1])
        saved = await get_memory(store, "u1", original.memory_id, "p1")
        if case == "success":
            assert saved.content == content and "已更新" in feedback.content
            assert saved.memory_id == original.memory_id
            assert saved.created_at == original.created_at
            assert saved.source_thread_id == "source-A"
            assert saved.updated_from_thread_id == "revise-thread"
            assert saved.updated_at is not None
            assert (await store.asearch(("users", "u1", "projects", "p1", "memories"),
                                        query="英文注释", limit=1))[0].score > 0.99
        else:
            assert saved == original
            assert "参数不合法" in feedback.content if case == "invalid-content" else "未找到" in feedback.content
        assert len(await store.asearch(("users", "u1", "projects", "p1", "memories"))) == 1
        checkpoint = await graph.aget_state(config)
        assert any(isinstance(message, ToolMessage) and message.tool_call_id == "revise-call"
                   and message.status == expected_status for message in checkpoint.values["messages"])
    assert set(revise_memory.tool_call_schema.model_json_schema()["properties"]) == {"memory_id", "new_content", "scope"}


@pytest.mark.asyncio
@pytest.mark.parametrize(("case", "user", "project", "scope", "target_project", "deleted"), [
    ("project-success", "u1", "p1", "project", "p1", True),
    ("user-success", "u1", "p2", "user", None, True),
    ("wrong-user", "u2", "p1", "project", "p1", False),
    ("wrong-project", "u1", "p2", "project", "p1", False),
    ("user-must-not-delete-project", "u1", "p1", "user", "p1", False),
    ("project-must-not-delete-user", "u1", "p1", "project", None, False),
    ("missing", "u1", "p1", "project", "p1", False),
])
async def test_forget_tool_respects_scope_and_returns_feedback_in_graph(
    tmp_path, monkeypatch, case, user, project, scope, target_project, deleted,
):
    from app.agent import factory
    from app.memory import runtime
    from app.memory.models import MemoryItem
    from app.memory.store import get_memory, save_memory, search_memories
    from app.tools.long_term_memory_tools import forget_memory

    monkeypatch.setattr(runtime, "DashScopeEmbedder", lambda **kwargs: LocalEmbedder())
    target = MemoryItem(user_id="u1", project_id=target_project, kind="fact",
                        content="中文测试记录", source_thread_id="source-A")
    survivor = MemoryItem(user_id="u1", project_id=target_project, kind="fact",
                          content="保留 Redis 记录", source_thread_id="source-A")
    key = "missing-id" if case == "missing" else target.memory_id
    model = RecordingModel(responses=[
        AIMessage(content="", tool_calls=[{"name": "forget_memory",
            "args": {"memory_id": key, "scope": scope}, "id": "forget-call", "type": "tool_call"}]),
        AIMessage(content="已收到删除工具反馈"),
    ])
    monkeypatch.setattr(factory, "model", model)
    config = {"configurable": {"thread_id": "forget-thread"}}
    context = WorkingMemoryContext(user_id=user, project_id=project,
        thread_id="forget-thread", initial_goal="用户明确要求删除指定长期记忆")
    async with open_checkpointer(tmp_path / "forget.sqlite") as saver, open_memory_store(backend="memory") as store:
        await save_memory(store, target)
        await save_memory(store, survivor)
        graph = factory.create_main_agent(saver, store=store)
        result = await graph.ainvoke({"messages": [HumanMessage(content=f"请删除记忆 {key}，范围 {scope}")]},
                                     config, context=context)
        pending = await graph.aget_state(config)
        assert len(pending.interrupts) == 1
        assert await get_memory(store, "u1", target.memory_id, target_project) == target
        assert not any(isinstance(message, ToolMessage) and message.tool_call_id == "forget-call"
                       for message in result["messages"])
        command = await prepare_resume_command(
            agent=graph, context=context,
            checkpoint_id=pending.config["configurable"]["checkpoint_id"],
            interrupt_id=pending.interrupts[0].id,
            value={"decisions": [{"type": "approve"}]},
        )
        result = await graph.ainvoke(command, config, context=context)
        assert "forget_memory" in model.bound_names
        feedback = next(message for message in result["messages"]
                        if isinstance(message, ToolMessage) and message.tool_call_id == "forget-call")
        assert feedback.status == "success"
        assert any(isinstance(message, ToolMessage) and message.tool_call_id == "forget-call"
                   and message.content == feedback.content for message in model.seen[-1])
        assert await get_memory(store, "u1", survivor.memory_id, target_project) == survivor
        found = await get_memory(store, "u1", target.memory_id, target_project)
        matches = await search_memories(store, "u1", "中文", project_id=target_project)
        if deleted:
            assert found is None
            assert "已经删除" in feedback.content and target.memory_id in feedback.content
            assert [memory.memory_id for memory in matches] == [survivor.memory_id]
        else:
            assert found == target
            assert "未找到" in feedback.content
            assert {memory.memory_id for memory in matches} == {target.memory_id, survivor.memory_id}
    assert set(forget_memory.tool_call_schema.model_json_schema()["properties"]) == {"memory_id", "scope"}


@pytest.mark.asyncio
@pytest.mark.parametrize("tool_name", ["revise_memory", "forget_memory"])
@pytest.mark.parametrize("decision", ["approve", "reject"])
async def test_memory_approval_through_http_survives_checkpoint_reopen(
    tool_name, decision, tmp_path, monkeypatch,
):
    from httpx import ASGITransport, AsyncClient
    from app.agent import factory, main_agent
    from app.api import server
    from app.memory import runtime
    from app.memory.models import MemoryItem
    from app.memory.store import get_memory, save_memory

    monkeypatch.setattr(runtime, "DashScopeEmbedder", lambda **kwargs: LocalEmbedder())
    monkeypatch.setenv("MEMORY_USER_ID", "u1")
    monkeypatch.setenv("AGENT_REVIEW_TOKEN", "offline-review-token")
    monkeypatch.setattr(main_agent, "project_root_path", tmp_path / "app")
    monkeypatch.setattr(server, "active_tasks", {})
    monkeypatch.setattr(server, "running_tasks", set())
    monkeypatch.setattr(server, "thread_locks", {})
    events = []
    monkeypatch.setattr(main_agent.monitor, "_emit", lambda *args: events.append(args))
    monkeypatch.setattr(server.app.state, "agent", None, raising=False)

    original = MemoryItem(user_id="u1", project_id="p1", kind="fact",
                          content="原来的中文记忆", source_thread_id="source-A")
    survivor = MemoryItem(user_id="u1", project_id="p1", kind="fact",
                          content="这条 Redis 记忆应保留", source_thread_id="source-A")
    args = {"memory_id": original.memory_id, "scope": "project"}
    if tool_name == "revise_memory":
        args["new_content"] = "更新后的中文记忆"
    model = RecordingModel(responses=[
        AIMessage(content="", tool_calls=[{
            "name": tool_name, "args": args, "id": "reviewed-call", "type": "tool_call",
        }]),
        AIMessage(content="已收到人工决定和工具反馈"),
    ])
    monkeypatch.setattr(factory, "model", model)
    thread = f"approval-{tool_name}-{decision}"
    config = {"configurable": {"thread_id": thread}}
    url = f"/api/task/{thread}"
    query = {"project_id": "p1"}
    headers = {"Authorization": "Bearer offline-review-token"}
    path = tmp_path / "approval.sqlite"

    async with open_memory_store(backend="memory") as store:
        await save_memory(store, original)
        await save_memory(store, survivor)
        async with open_checkpointer(path) as saver:
            graph = factory.create_main_agent(saver, store=store)
            monkeypatch.setattr(server.app.state, "agent", graph)
            async with AsyncClient(transport=ASGITransport(app=server.app), base_url="http://test") as client:
                started = await client.post("/api/task", json={
                    "query": "请操作指定项目记忆，等待人工审批", "thread_id": thread, "project_id": "p1",
                })
                assert started.status_code == 200
                await asyncio.gather(*list(server.running_tasks))
            before = await graph.aget_state(config)
            assert len(before.interrupts) == 1
            request = before.interrupts[0].value
            assert request["action_requests"][0]["name"] == tool_name
            assert request["action_requests"][0]["args"] == args
            assert request["review_configs"] == [{
                "action_name": tool_name, "allowed_decisions": ["approve", "reject"],
            }]
            assert await get_memory(store, "u1", original.memory_id, "p1") == original
            assert not any(isinstance(message, ToolMessage) and message.tool_call_id == "reviewed-call"
                           for message in before.values["messages"])
            assert any(event[0] == "task_interrupted" for event in events)

        # 重新建立 SQLite 连接和主 Agent，待审操作仍来自保存的检查点。
        async with open_checkpointer(path) as saver:
            graph = factory.create_main_agent(saver, store=store)
            monkeypatch.setattr(server.app.state, "agent", graph)
            async with AsyncClient(
                transport=ASGITransport(app=server.app), base_url="http://test", headers=headers,
            ) as client:
                status = await client.get(url + "/interrupts", params=query)
                assert status.status_code == 200
                pending = status.json()
                assert pending["checkpoint_id"] == before.config["configurable"]["checkpoint_id"]
                assert pending["interrupts"][0]["id"] == before.interrupts[0].id
                selected = {"type": decision}
                if decision == "reject":
                    selected["message"] = "请保留原来的记忆"
                reply = {
                    "checkpoint_id": pending["checkpoint_id"],
                    "interrupt_id": pending["interrupts"][0]["id"],
                    "value": {"decisions": [selected]},
                }
                denied = await client.post(
                    url + "/resume", params=query, json=reply,
                    headers={"Authorization": "Bearer wrong-token"},
                )
                assert denied.status_code == 401
                malformed = await client.post(url + "/resume", params=query, json={
                    **reply, "value": {"decisions": [{"type": "edit", "edited_action": {}}]},
                })
                assert malformed.status_code == 409
                still_pending = await graph.aget_state(config)
                assert still_pending.config == before.config
                assert await get_memory(store, "u1", original.memory_id, "p1") == original

                replies = await asyncio.gather(*[
                    client.post(url + "/resume", params=query, json=reply) for _ in range(2)
                ])
                assert sorted(response.status_code for response in replies) == [200, 409]
                await asyncio.gather(*list(server.running_tasks))
                replay = await client.post(url + "/resume", params=query, json=reply)
                assert replay.status_code == 409

            after = await graph.aget_state(config)
            assert after.interrupts == ()
            assert len([message for message in after.values["messages"] if isinstance(message, HumanMessage)]) == 1
            feedback = next(message for message in after.values["messages"]
                            if isinstance(message, ToolMessage) and message.tool_call_id == "reviewed-call")
            saved = await get_memory(store, "u1", original.memory_id, "p1")
            if decision == "reject":
                assert saved == original
                assert feedback.status == "error"
                assert "请保留原来的记忆" in feedback.content
            elif tool_name == "revise_memory":
                assert feedback.status == "success"
                assert saved.content == args["new_content"]
                assert saved.memory_id == original.memory_id
                assert saved.updated_from_thread_id == thread
            else:
                assert feedback.status == "success"
                assert saved is None
            assert await get_memory(store, "u1", survivor.memory_id, "p1") == survivor
            assert any(isinstance(message, ToolMessage) and message.tool_call_id == "reviewed-call"
                       and message.status == feedback.status for message in model.seen[-1])
            assert not any(event[0] == "error" for event in events)


@pytest.mark.asyncio
async def test_batched_memory_approval_matches_decisions_in_original_order(tmp_path, monkeypatch):
    from app.agent import factory
    from app.memory import runtime
    from app.memory.models import MemoryItem
    from app.memory.store import get_memory, save_memory

    monkeypatch.setattr(runtime, "DashScopeEmbedder", lambda **kwargs: LocalEmbedder())
    first = MemoryItem(user_id="u1", project_id="p1", kind="fact",
                       content="第一条原始记忆", source_thread_id="source")
    second = MemoryItem(user_id="u1", project_id="p1", kind="fact",
                        content="第二条保留记忆", source_thread_id="source")
    model = RecordingModel(responses=[
        AIMessage(content="", tool_calls=[
            {"name": "revise_memory", "args": {"memory_id": first.memory_id, "scope": "project",
             "new_content": "第一条已更新"}, "id": "first-call", "type": "tool_call"},
            {"name": "forget_memory", "args": {"memory_id": second.memory_id, "scope": "project"},
             "id": "second-call", "type": "tool_call"},
        ]),
        AIMessage(content="已处理两项决定"),
    ])
    monkeypatch.setattr(factory, "model", model)
    context = WorkingMemoryContext(user_id="u1", project_id="p1", thread_id="batch-review", initial_goal="批量审批")
    config = {"configurable": {"thread_id": context.thread_id}}
    async with open_memory_store(backend="memory") as store, open_checkpointer(tmp_path / "batch.sqlite") as saver:
        await save_memory(store, first)
        await save_memory(store, second)
        graph = factory.create_main_agent(saver, store=store)
        await graph.ainvoke({"messages": [HumanMessage(content="请处理指定的两条记忆")]}, config, context=context)
        snapshot = await graph.aget_state(config)
        assert len(snapshot.interrupts) == 1
        assert [action["name"] for action in snapshot.interrupts[0].value["action_requests"]] == [
            "revise_memory", "forget_memory",
        ]
        target = dict(agent=graph, context=context,
                      checkpoint_id=snapshot.config["configurable"]["checkpoint_id"],
                      interrupt_id=snapshot.interrupts[0].id)
        with pytest.raises(ValueError, match="审批和操作不一致"):
            await prepare_resume_command(**target, value={"decisions": [{"type": "approve"}]})
        assert await get_memory(store, "u1", first.memory_id, "p1") == first
        assert await get_memory(store, "u1", second.memory_id, "p1") == second
        command = await prepare_resume_command(**target, value={"decisions": [
            {"type": "approve"}, {"type": "reject", "message": "第二条应当保留"},
        ]})
        result = await graph.ainvoke(command, config, context=context)
        assert (await get_memory(store, "u1", first.memory_id, "p1")).content == "第一条已更新"
        assert await get_memory(store, "u1", second.memory_id, "p1") == second
        feedback = {message.tool_call_id: message for message in result["messages"] if isinstance(message, ToolMessage)}
        assert feedback["first-call"].status == "success"
        assert feedback["second-call"].status == "error"
        assert "第二条应当保留" in feedback["second-call"].content


@pytest.mark.asyncio
@pytest.mark.parametrize("tool_name", ["revise_memory", "forget_memory"])
async def test_real_validation_script_approval_adapter_with_local_services(tool_name, tmp_path, monkeypatch):
    from scripts.validate_memory_agent import invoke
    from app.agent import factory
    from app.memory import runtime
    from app.memory.models import MemoryItem
    from app.memory.store import get_memory, save_memory

    monkeypatch.setattr(runtime, "DashScopeEmbedder", lambda **kwargs: LocalEmbedder())
    original = MemoryItem(user_id="u1", project_id="p1", kind="fact",
                          content="原始中文记忆", source_thread_id="source")
    args = {"memory_id": original.memory_id, "scope": "project"}
    if tool_name == "revise_memory":
        args["new_content"] = "已更新的中文记忆"
    model = RecordingModel(responses=[
        AIMessage(content="", tool_calls=[{
            "name": tool_name, "args": args, "id": "script-call", "type": "tool_call",
        }]),
        AIMessage(content="工具已执行"),
    ])
    monkeypatch.setattr(factory, "model", model)
    async with open_memory_store(backend="memory") as store, open_checkpointer(tmp_path / "script.sqlite") as saver:
        await save_memory(store, original)
        expected = (await store.aget(("users", "u1", "projects", "p1", "memories"), original.memory_id)).value
        _, _, results, trace = await invoke(
            saver, store, "u1", "p1", "script-adapter", "请操作指定记忆",
            approved_action={"name": tool_name, "args": args}, expected_record=expected,
        )
        assert trace["approval"]["record_unchanged_before_approval"] is True
        assert trace["approval"]["action"] == {"name": tool_name, "args": args}
        assert trace["final_answer"] == "工具已执行"
        assert any(result.tool_call_id == "script-call" and result.status == "success" for result in results)
        saved = await get_memory(store, "u1", original.memory_id, "p1")
        if tool_name == "revise_memory":
            assert saved.content == args["new_content"]
        else:
            assert saved is None
