"""验证消息清理与归档原文读取，模型和运行目录使用本地测试替身。"""

from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

from langchain_core.exceptions import OutputParserException
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from pydantic import Field, ValidationError
import pytest

from app.agent import context_management as cm
from app.api.context import reset_session_context, set_session_context, set_thread_context
from app.memory.checkpointer import open_checkpointer
from app.memory.state import WorkingMemoryContext
from app.memory.middleware import WORKING_MEMORY_MESSAGE_SOURCES, WorkingMemoryMiddleware, build_working_memory_messages
from app.tools.upload_file_read_tool import read_file_content


def tool_result(**updates):
    values = {
        "id": "message-1", "name": "read_file_content", "tool_call_id": "call-1",
        "content": "中文原文 [KB:证据1]\n" * 800,
        "additional_kwargs": {"source": "原有元数据"},
    }
    values.update(updates)
    return ToolMessage(**values)


@pytest.fixture
def archive_context(tmp_path, monkeypatch):
    context = WorkingMemoryContext(user_id="archive-user", project_id="project-a", thread_id="archive-thread", initial_goal="验收归档")
    session = tmp_path / "app" / "output" / f"session_{context.thread_id}"
    session_token = set_session_context(str(session))
    thread_token = set_thread_context(context.thread_id)
    from app.api.monitor import monitor
    monkeypatch.setattr(monitor, "_emit", lambda *args: None)
    try:
        yield context, session
    finally:
        reset_session_context(session_token, thread_token)


def test_cleanup_preserves_protocol_and_skips_already_cleared_message():
    message = tool_result()
    before = deepcopy(message.model_dump())
    cleared = cm.clear_tool_result_content(message, archive_ref="context_history/中文.json", estimated_tokens=8000)
    assert cleared is not message
    assert message.model_dump() == before
    expected = before | {
        "content": cleared.content,
        "additional_kwargs": {"source": "原有元数据", "context_cleared": True},
    }
    assert cleared.model_dump() == expected
    assert json.loads(cleared.content)["archive_ref"] == "context_history/中文.json"
    assert "中文" in cleared.content
    assert not cm.is_clearable_tool_result(message=cleared, archived_tool_call_ids={message.tool_call_id})


@pytest.mark.parametrize("reference,tokens", [("", 1), ("  ", 1), (None, 1), ("archive.json", 0), ("archive.json", -1)])
def test_cleanup_rejects_invalid_reference_or_token_count(reference, tokens):
    with pytest.raises(ValueError):
        cm.clear_tool_result_content(tool_result(), archive_ref=reference, estimated_tokens=tokens)


@pytest.mark.parametrize("first,second,expected", [(500, 500, 0), (8000, 12000, 0), (8000, 13000, 2)])
def test_cleanup_plan_strict_threshold_and_recent_turn_protection(first, second, expected, monkeypatch):
    older_a = tool_result(tool_call_id="old-a")
    older_b = tool_result(tool_call_id="old-b")
    recent = tool_result(tool_call_id="recent")
    messages = [HumanMessage(content="旧问题"), older_a, older_b, HumanMessage(content="近期问题"), recent]
    before = deepcopy([message.model_dump() for message in messages])

    def count(messages):
        assert isinstance(messages, list) and len(messages) == 1
        return {"old-a": first, "old-b": second}[messages[0].tool_call_id]

    monkeypatch.setattr(cm, "count_tokens_approximately", count)
    plan = cm.plan_tool_result_cleanup(messages, archived_tool_call_ids={"old-a", "old-b", "recent"}, keep_recent_turns=1)
    assert len(plan) == expected
    assert [message.model_dump() for message in messages] == before


def test_archive_round_trip_reuses_file_and_existing_reader(archive_context, monkeypatch):
    context, session = archive_context
    message = tool_result()
    reference = cm.archive_tool_result(message, context=context)
    target = session / reference
    assert not Path(reference).is_absolute()
    assert target.is_file()
    assert list(session.rglob("*.tmp")) == []
    before = target.stat().st_mtime_ns

    def unexpected_write(*args, **kwargs):
        pytest.fail("已有相同归档应直接复用")

    monkeypatch.setattr(cm.os, "replace", unexpected_write)
    assert cm.archive_tool_result(message, context=context) == reference
    assert target.stat().st_mtime_ns == before
    content = read_file_content.invoke({"filename": reference})
    restored = ToolMessage.model_validate(json.loads(content)["message"])
    assert restored.model_dump() == message.model_dump()
    assert len(list(session.rglob("*.json"))) == 1


def test_archive_changed_content_and_scope_get_distinct_references(archive_context):
    context, session = archive_context
    original = tool_result()
    first = cm.archive_tool_result(original, context=context)
    second = cm.archive_tool_result(original.model_copy(update={"content": "同一调用的新结果"}), context=context)
    third = cm.archive_tool_result(original, context=context.model_copy(update={"project_id": "other-project"}))
    assert len({first, second, third}) == 3
    assert json.loads((session / first).read_text())["message"]["content"] == original.content
    assert json.loads((session / second).read_text())["message"]["content"] == "同一调用的新结果"


def test_archive_publication_failure_leaves_no_partial_file(archive_context, monkeypatch):
    context, session = archive_context

    def fail(*args, **kwargs):
        raise OSError("模拟发布失败")

    monkeypatch.setattr(cm.os, "replace", fail)
    with pytest.raises(OSError, match="发布失败"):
        cm.archive_tool_result(tool_result(), context=context)
    assert list(session.rglob("*.json")) == []
    assert list(session.rglob("*.tmp")) == []


def test_archive_detects_changed_file_instead_of_reusing_bad_content(archive_context):
    context, session = archive_context
    message = tool_result()
    reference = cm.archive_tool_result(message, context=context)
    target = session / reference
    target.write_text("损坏的归档", encoding="utf-8")
    with pytest.raises(ValueError, match="不一致"):
        cm.archive_tool_result(message, context=context)
    assert target.read_text(encoding="utf-8") == "损坏的归档"


def test_archive_rejects_wrong_runtime_thread_and_missing_session(tmp_path, monkeypatch):
    context = WorkingMemoryContext(user_id="u", project_id="p", thread_id="t", initial_goal="目标")
    monkeypatch.setattr(cm, "get_session_context", lambda: None)
    with pytest.raises(ValueError, match="运行上下文"):
        cm.archive_tool_result(tool_result(), context=context)
    monkeypatch.setattr(cm, "get_session_context", lambda: str(tmp_path))
    monkeypatch.setattr(cm, "get_thread_context", lambda: "other-thread")
    with pytest.raises(ValueError, match="运行上下文"):
        cm.archive_tool_result(tool_result(), context=context)
    assert list(tmp_path.iterdir()) == []


def test_archive_rejects_symlink_escape(archive_context, tmp_path):
    context, session = archive_context
    outside = tmp_path / "outside"
    outside.mkdir()
    session.mkdir(parents=True)
    (session / "context_history").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="escapes"):
        cm.archive_tool_result(tool_result(), context=context)
    assert list(outside.iterdir()) == []


def test_concurrent_identical_archive_writes_publish_one_complete_result(archive_context):
    context, session = archive_context
    message = tool_result()
    copies = [copy_context() for _ in range(4)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        references = list(pool.map(lambda copied: copied.run(cm.archive_tool_result, message, context=context), copies))
    assert len(set(references)) == 1
    assert len(list(session.rglob("*.json"))) == 1
    assert list(session.rglob("*.tmp")) == []
    assert json.loads((session / references[0]).read_text())["message"] == message.model_dump(mode="json")


class RecordingModel(FakeMessagesListChatModel):
    seen: list = Field(default_factory=list)

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.seen.append(deepcopy(messages))
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        return self._generate(messages, stop=stop, **kwargs)


@pytest.mark.asyncio
async def test_reopened_checkpoint_reads_archived_original_through_main_agent(
    archive_context, tmp_path, monkeypatch,
):
    from app.agent import factory, main_agent

    context, session = archive_context
    original = tool_result()
    reference = cm.archive_tool_result(original, context=context)
    cleared = cm.clear_tool_result_content(original, archive_ref=reference, estimated_tokens=8000)
    checkpoint = tmp_path / "state.sqlite"
    config = {"configurable": {"thread_id": context.thread_id}}
    initial_model = RecordingModel(responses=[AIMessage(content="历史结果已归档")])
    monkeypatch.setattr(factory, "model", initial_model)
    async with open_checkpointer(checkpoint) as saver:
        graph = factory.create_main_agent(saver)
        await graph.ainvoke({"messages": [
            HumanMessage(content="旧问题"),
            AIMessage(content="", tool_calls=[{"name": "read_file_content", "args": {"filename": "source.txt"},
                                               "id": "call-1", "type": "tool_call"}]),
            cleared,
        ]}, config, context=context)

    reader_model = RecordingModel(responses=[
        AIMessage(content="", tool_calls=[{"name": "read_file_content", "args": {"filename": reference},
                                           "id": "read-archive", "type": "tool_call"}]),
        AIMessage(content="已经读取历史归档"),
    ])
    monkeypatch.setattr(factory, "model", reader_model)
    monkeypatch.setenv("MEMORY_USER_ID", context.user_id)
    monkeypatch.setattr(main_agent, "project_root_path", tmp_path / "app")
    async with open_checkpointer(checkpoint) as saver:
        graph = factory.create_main_agent(saver)
        await main_agent.run_deep_agent("读取上次归档", context.thread_id, agent=graph, project_id=context.project_id)
        saved = await graph.aget_state(config)
    feedback = next(message for message in saved.values["messages"]
                    if isinstance(message, ToolMessage) and message.tool_call_id == "read-archive")
    assert feedback.status == "success"
    assert json.loads(feedback.content)["message"] == original.model_dump(mode="json")
    assert (session / reference).is_file()
    assert any(isinstance(message, ToolMessage) and message.tool_call_id == "read-archive"
               and json.loads(message.content)["message"]["content"] == original.content
               for message in reader_model.seen[-1])
    assert any(isinstance(message, SystemMessage) and "历史工具结果归档" in str(message.content)
               for message in reader_model.seen[-1])


def conversation(turns=8):
    messages = []
    for index in range(turns):
        messages.extend([
            HumanMessage(id=f"human-{index}", content=f"第{index}轮用户要求"),
            AIMessage(id=f"call-message-{index}", content="", tool_calls=[{
                "name": "read_file_content", "args": {"filename": f"source-{index}.txt"},
                "id": f"call-{index}", "type": "tool_call",
            }]),
            tool_result(id=f"tool-{index}", tool_call_id=f"call-{index}", content=f"第{index}轮原文\n" + "x" * 50_000),
            AIMessage(id=f"answer-{index}", content=f"第{index}轮结论"),
        ])
    return messages


def test_middleware_archives_old_results_and_preserves_recent_six_turns(archive_context):
    from langgraph.graph.message import add_messages

    context, session = archive_context
    messages = conversation()
    before = deepcopy([message.model_dump() for message in messages])
    middleware = cm.ToolResultCleanupMiddleware()
    update = middleware.before_model({"messages": messages}, SimpleNamespace(context=context))
    assert {message.id for message in update["messages"]} == {"tool-0", "tool-1"}
    merged = add_messages(messages, update["messages"])
    assert len(merged) == len(messages)
    assert [message.id for message in merged] == [message.id for message in messages]
    assert [message.model_dump() for message in merged[8:]] == before[8:]
    for index in (0, 1):
        original = messages[index * 4 + 2]
        cleared = merged[index * 4 + 2]
        assert cleared.tool_call_id == original.tool_call_id
        reference = json.loads(cleared.content)["archive_ref"]
        assert json.loads((session / reference).read_text())["message"] == original.model_dump(mode="json")
    assert [message.model_dump() for message in messages] == before
    assert middleware.before_model({"messages": merged}, SimpleNamespace(context=context)) is None
    assert len(list(session.rglob("*.json"))) == 2


def test_middleware_requires_strict_batch_threshold(archive_context):
    context, session = archive_context
    messages = conversation(turns=2)
    tokens = cm.count_tokens_approximately([messages[2]])
    middleware = cm.ToolResultCleanupMiddleware(keep_recent_turns=1, batch_token_threshold=tokens)
    assert middleware.before_model({"messages": messages}, SimpleNamespace(context=context)) is None
    assert len(list(session.rglob("*.json"))) == 1
    middleware.batch_token_threshold = tokens - 1
    update = middleware.before_model({"messages": messages}, SimpleNamespace(context=context))
    assert [message.id for message in update["messages"]] == ["tool-0"]


def test_middleware_keeps_original_when_archiving_fails(archive_context, monkeypatch, caplog):
    context, session = archive_context
    messages = conversation()
    before = deepcopy([message.model_dump() for message in messages])

    def fail(*args, **kwargs):
        raise OSError("test-secret-must-stay-private")

    monkeypatch.setattr(cm, "archive_tool_result", fail)
    assert cm.ToolResultCleanupMiddleware().before_model({"messages": messages}, SimpleNamespace(context=context)) is None
    assert [message.model_dump() for message in messages] == before
    assert "OSError" in caplog.text
    assert "test-secret-must-stay-private" not in caplog.text
    assert list(session.rglob("*.json")) == []


def test_failed_archive_with_reused_call_id_does_not_trigger_partial_cleanup(archive_context, monkeypatch):
    context, session = archive_context
    messages = conversation()
    messages[1].tool_calls[0]["id"] = "reused-call"
    messages[2].tool_call_id = "reused-call"
    messages[5].tool_calls[0]["id"] = "reused-call"
    messages[6].tool_call_id = "reused-call"
    writer = cm.archive_tool_result

    def partial(message, *, context):
        if message.id == "tool-1":
            raise OSError("模拟第二条归档失败")
        return writer(message, context=context)

    monkeypatch.setattr(cm, "archive_tool_result", partial)
    assert cm.ToolResultCleanupMiddleware().before_model({"messages": messages}, SimpleNamespace(context=context)) is None
    assert len(list(session.rglob("*.json"))) == 1
    assert all(not message.additional_kwargs.get("context_cleared") for message in messages)


@pytest.mark.parametrize("changes", [
    {"status": "error"},
    {"name": "forget_memory"},
    {"content": [{"type": "text", "text": "多模态消息"}]},
    {"name": "search_knowledge", "content": '{"status":"error"}'},
    {"additional_kwargs": {"context_cleared": True}},
    {"id": None},
    {"content": "短结果"},
])
def test_middleware_skips_protected_or_small_results(changes, archive_context):
    context, session = archive_context
    messages = conversation(turns=2)
    messages[2] = messages[2].model_copy(update=changes)
    middleware = cm.ToolResultCleanupMiddleware(keep_recent_turns=1, batch_token_threshold=1)
    assert middleware.before_model({"messages": messages}, SimpleNamespace(context=context)) is None
    assert list(session.rglob("*.json")) == []


@pytest.mark.parametrize("cutoff_turns,expected_ids", [(2, {"tool-2", "tool-3"}), (4, set())])
def test_middleware_skips_history_already_covered_by_builtin_summary(cutoff_turns, expected_ids, archive_context):
    context, session = archive_context
    messages = conversation(turns=10)
    event = {"cutoff_index": cutoff_turns * 4, "summary_message": HumanMessage(content="已有摘要")}
    update = cm.ToolResultCleanupMiddleware().before_model(
        {"messages": messages, "_summarization_event": event}, SimpleNamespace(context=context),
    )
    actual_ids = {message.id for message in update["messages"]} if update else set()
    assert actual_ids == expected_ids
    assert len(list(session.rglob("*.json"))) == len(expected_ids)


@pytest.mark.parametrize("event", [False, {}, {"cutoff_index": -1, "summary_message": HumanMessage(content="摘要")},
                                     {"cutoff_index": 999, "summary_message": HumanMessage(content="摘要")}])
def test_middleware_preserves_messages_when_summary_boundary_is_invalid(event, archive_context):
    context, session = archive_context
    assert cm.ToolResultCleanupMiddleware().before_model(
        {"messages": conversation(), "_summarization_event": event}, SimpleNamespace(context=context),
    ) is None
    assert list(session.rglob("*.json")) == []


@pytest.mark.asyncio
async def test_async_middleware_offloads_file_work_and_preserves_context(archive_context, monkeypatch):
    import threading
    from app.api.context import get_session_context, get_thread_context

    context, session = archive_context
    main_thread = threading.get_ident()
    recorded = []
    writer = cm.archive_tool_result

    def record(message, *, context):
        recorded.append((threading.get_ident(), get_session_context(), get_thread_context()))
        return writer(message, context=context)

    monkeypatch.setattr(cm, "archive_tool_result", record)
    update = await cm.ToolResultCleanupMiddleware().abefore_model({"messages": conversation()}, SimpleNamespace(context=context))
    assert len(update["messages"]) == 2
    assert len(recorded) == 2
    assert all(thread_id != main_thread and directory == str(session) and thread == context.thread_id
               for thread_id, directory, thread in recorded)


@pytest.mark.asyncio
async def test_factory_automatically_cleans_then_reopens_and_recalls_archive(archive_context, tmp_path, monkeypatch):
    from app.agent import factory, main_agent

    context, session = archive_context
    messages = conversation()
    before = deepcopy([message.model_dump() for message in messages])
    model = RecordingModel(responses=[AIMessage(content="已收到本轮上下文")])
    monkeypatch.setattr(factory, "model", model)
    path = tmp_path / "automatic.sqlite"
    config = {"configurable": {"thread_id": context.thread_id}}
    async with open_checkpointer(path) as saver:
        graph = factory.create_main_agent(saver)
        result = await graph.ainvoke({"messages": messages}, config, context=context)
        snapshot = await graph.aget_state(config)
    cleaned = [message for message in result["messages"] if message.additional_kwargs.get("context_cleared")]
    assert {message.id for message in cleaned} == {"tool-0", "tool-1"}
    assert len(result["messages"]) == len(messages) + 1
    assert [message.model_dump() for message in result["messages"][8:-1]] == before[8:]
    assert snapshot.values["working_memory"]["goal"] == context.initial_goal
    seen = {message.id: message for message in model.seen[0]}
    assert seen["tool-0"].additional_kwargs["context_cleared"] is True
    assert seen["tool-1"].additional_kwargs["context_cleared"] is True
    assert seen["human-0"].content == messages[0].content
    reference = json.loads(seen["tool-0"].content)["archive_ref"]
    reader = RecordingModel(responses=[
        AIMessage(content="", tool_calls=[{"name": "read_file_content", "args": {"filename": reference},
                                           "id": "recall-original", "type": "tool_call"}]),
        AIMessage(content="已找回原始内容"),
    ])
    monkeypatch.setattr(factory, "model", reader)
    monkeypatch.setenv("MEMORY_USER_ID", context.user_id)
    monkeypatch.setattr(main_agent, "project_root_path", tmp_path / "app")
    async with open_checkpointer(path) as saver:
        graph = factory.create_main_agent(saver)
        await main_agent.run_deep_agent("查阅原文", context.thread_id, agent=graph, project_id=context.project_id)
        restored = await graph.aget_state(config)
    feedback = next(message for message in restored.values["messages"]
                    if isinstance(message, ToolMessage) and message.tool_call_id == "recall-original")
    assert json.loads(feedback.content)["message"] == messages[2].model_dump(mode="json")
    assert (session / reference).is_file()


@pytest.mark.asyncio
async def test_validation_script_readonly_phase_works_with_cleanup_hook(tmp_path, monkeypatch):
    from langgraph.store.memory import InMemoryStore
    from scripts.validate_memory_agent import invoke
    from app.agent import factory
    from app.memory.models import MemoryItem
    from app.memory.store import save_memory

    store = InMemoryStore()
    item = MemoryItem(user_id="u1", project_id="p1", kind="fact", content="中文注释约定", source_thread_id="source")
    await save_memory(store, item)
    model = RecordingModel(responses=[
        AIMessage(content="", tool_calls=[{"name": "recall_memories", "args": {"query": "中文", "scope": "project"},
                                           "id": "script-recall", "type": "tool_call"}]),
        AIMessage(content="已读取约定"),
    ])
    monkeypatch.setattr(factory, "model", model)
    async with open_checkpointer(tmp_path / "script.sqlite") as saver:
        _, _, results, trace = await invoke(saver, store, "u1", "p1", "recall", "读取已有约定")
    assert trace["final_answer"] == "已读取约定"
    assert results[0].status == "success"
    assert item.memory_id in results[0].content


@pytest.fixture
def summary_payload():
    return {
        "original_goal": "开发检索系统",
        "decisions": ["使用 Redis 保存向量，便于复用已有服务"],
        "completed_work": ["已接通向量检索"],
        "in_progress": ["开发上下文摘要"],
        "next_steps": ["接入摘要中间件"],
        "references": ["app/agent/context_management.py"],
        "errors_and_fixes": [],
        "user_preferences": ["代码注释使用中文"],
    }


@pytest.mark.parametrize("field", list(cm.ContextSummary.model_fields))
def test_summary_schema_requires_each_section(summary_payload, field):
    summary_payload.pop(field)
    with pytest.raises(ValidationError):
        cm.ContextSummary.model_validate(summary_payload)


def test_summary_schema_rejects_blank_items_and_extra_fields(summary_payload):
    empty_sections = {name: [] for name in summary_payload if name != "original_goal"}
    summary = cm.ContextSummary(original_goal="开发检索系统", **empty_sections)
    assert summary.decisions == []
    for field in empty_sections:
        with pytest.raises(ValidationError):
            cm.ContextSummary.model_validate({**summary_payload, field: ["   "]})
    with pytest.raises(ValidationError):
        cm.ContextSummary.model_validate({**summary_payload, "original_goal": "   "})
    with pytest.raises(ValidationError):
        cm.ContextSummary.model_validate({**summary_payload, "extra": []})
    trimmed = cm.ContextSummary.model_validate({**summary_payload, "decisions": ["  已确定的决策  "]})
    assert trimmed.decisions == ["已确定的决策"]


@pytest.mark.asyncio
@pytest.mark.parametrize("has_previous", [False, True])
async def test_summarize_context_preserves_inputs_and_anchors_goal(summary_payload, has_previous):
    previous = cm.ContextSummary.model_validate(summary_payload) if has_previous else None
    messages = [
        HumanMessage(content="先完成摘要生成"),
        AIMessage(content="", tool_calls=[{
            "name": "read_file_content", "args": {"filename": "source.txt"},
            "id": "summary-read", "type": "tool_call",
        }]),
        tool_result(tool_call_id="summary-read", content="文件内容"),
        AIMessage(content="已读取实现"),
    ]
    before = deepcopy([message.model_dump() for message in messages])
    previous_before = previous.model_dump() if previous is not None else None
    model_response = {**summary_payload, "original_goal": "模型改写的目标"}
    model = RecordingModel(responses=[AIMessage(content="", tool_calls=[{
        "name": "ContextSummary", "args": model_response,
        "id": "summary-output", "type": "tool_call",
    }])])
    result = await cm.summarize_context(
        model, messages, original_goal="开发检索系统", previous_summary=previous,
    )
    assert isinstance(result, cm.ContextSummary)
    assert result.model_dump() == summary_payload
    assert len(model.seen) == 1
    system, human = model.seen[0]
    assert isinstance(system, SystemMessage) and system.content
    assert isinstance(human, HumanMessage)
    payload = json.loads(human.content)
    assert set(payload) == {"original_goal", "previous_summary", "messages"}
    assert payload["original_goal"] == "开发检索系统"
    assert payload["previous_summary"] == previous_before
    assert payload["messages"] == [message.model_dump(mode="json") for message in messages]
    assert [message.model_dump() for message in messages] == before
    if previous is not None:
        assert previous.model_dump() == previous_before


@pytest.mark.asyncio
@pytest.mark.parametrize("goal", ["", " ", "\t\n"])
async def test_summarize_context_rejects_empty_goal_before_model_call(goal):
    model = RecordingModel(responses=[AIMessage(content="不应调用")])
    with pytest.raises(ValueError, match="原始任务不能为空"):
        await cm.summarize_context(model, [], original_goal=goal)
    assert model.seen == []


@pytest.mark.asyncio
async def test_summarize_context_raises_when_model_returns_no_summary():
    model = RecordingModel(responses=[AIMessage(content="没有调用结构化输出工具")])
    with pytest.raises(OutputParserException, match="没有返回对话摘要"):
        await cm.summarize_context(model, [HumanMessage(content="开始开发")], original_goal="开发检索系统")


@pytest.mark.asyncio
async def test_summarize_context_propagates_invalid_output(summary_payload):
    invalid = {**summary_payload, "decisions": ["   "]}
    model = RecordingModel(responses=[AIMessage(content="", tool_calls=[{
        "name": "ContextSummary", "args": invalid,
        "id": "invalid-summary", "type": "tool_call",
    }])])
    with pytest.raises(ValidationError):
        await cm.summarize_context(model, [HumanMessage(content="开始开发")], original_goal="开发检索系统")


@pytest.mark.asyncio
async def test_summarize_context_propagates_parser_and_service_errors(monkeypatch):
    from langchain_core.runnables import RunnableLambda

    model = RecordingModel(responses=[AIMessage(content="未使用")])
    errors = [OutputParserException("模拟解析失败"), TimeoutError("模拟服务超时")]
    for error in errors:
        async def fail(_messages, failure=error):
            raise failure

        monkeypatch.setattr(
            type(model), "with_structured_output",
            lambda self, schema: RunnableLambda(fail),
        )
        with pytest.raises(type(error)) as caught:
            await cm.summarize_context(model, [HumanMessage(content="开始开发")], original_goal="开发检索系统")
        assert caught.value is error


@pytest.mark.parametrize("turns", [0, 3, 4, 5, 6])
@pytest.mark.parametrize("has_summary", [False, True])
@pytest.mark.parametrize("has_tools", [False, True])
def test_structured_summary_cutoff_preserves_four_real_turns(turns, has_summary, has_tools):
    from deepagents.backends import StateBackend

    model = RecordingModel(responses=[AIMessage(content="未使用")], profile={"max_input_tokens": 1000})
    middleware = cm.StructuredSummaryMiddleware(model, backend=lambda runtime: StateBackend(runtime))
    messages = [HumanMessage(content="历史摘要", additional_kwargs={"lc_source": "summarization"})] if has_summary else []
    positions = []
    for turn in range(turns):
        positions.append(len(messages))
        messages.append(HumanMessage(content=f"第{turn + 1}轮问题"))
        if has_tools:
            messages.extend([
                AIMessage(content="", tool_calls=[{
                    "name": "read_file_content", "args": {"filename": "source.txt"},
                    "id": f"cutoff-call-{turn}", "type": "tool_call",
                }]),
                tool_result(tool_call_id=f"cutoff-call-{turn}", content="工具结果"),
            ])
        messages.append(AIMessage(content="回答"))
    before = deepcopy([message.model_dump() for message in messages])
    cutoff = middleware._determine_cutoff_index(messages)
    assert cutoff == (positions[-4] if turns > 4 else 0)
    assert [message.model_dump() for message in messages] == before
    if cutoff:
        older, recent = middleware._partition_messages(messages, cutoff)
        assert older == messages[:cutoff]
        assert isinstance(recent[0], HumanMessage)
        assert sum(isinstance(message, HumanMessage) for message in recent) == 4
        older_ids = {message.tool_call_id for message in older if isinstance(message, ToolMessage)}
        recent_ids = {message.tool_call_id for message in recent if isinstance(message, ToolMessage)}
        assert older_ids.isdisjoint(recent_ids)


def test_structured_summary_triggers_at_seventy_five_percent():
    from deepagents.backends import StateBackend

    model = RecordingModel(responses=[AIMessage(content="未使用")], profile={"max_input_tokens": 1000})
    middleware = cm.StructuredSummaryMiddleware(model, backend=lambda runtime: StateBackend(runtime))
    assert middleware.keep_recent_turns == 4
    assert not middleware._should_summarize([], 749)
    assert middleware._should_summarize([], 750)
    assert middleware._should_summarize([], 751)


@pytest.fixture
def structured_summary():
    from deepagents.backends import StateBackend

    model = RecordingModel(responses=[AIMessage(content="未使用")], profile={"max_input_tokens": 1000})
    return cm.StructuredSummaryMiddleware(model, backend=lambda runtime: StateBackend(runtime))


@pytest.fixture
def summary_request(structured_summary):
    from langchain.agents.middleware.types import ModelRequest
    from app.memory.working_memory import WorkingMemory

    def make(goal="开发检索系统"):
        memory = WorkingMemory(user_id="u", project_id="p", thread_id="t", goal=goal)
        return ModelRequest(
            model=structured_summary.model,
            messages=[HumanMessage(content="这是一条新的追问")],
            state={"working_memory": memory.model_dump(mode="json")},
        )

    return make


def test_summary_inputs_require_active_request(structured_summary):
    with pytest.raises(RuntimeError, match="当前模型请求"):
        structured_summary._get_summary_inputs([])


def test_summary_bridge_uses_saved_goal_and_preserves_request(structured_summary, summary_request, monkeypatch):
    request = summary_request()
    before = deepcopy(request.state)

    def parent(self, active, handler):
        assert active is request
        goal, previous, older = self._get_summary_inputs(active.messages)
        assert goal == "开发检索系统"
        assert previous is None
        assert older == active.messages and older is not active.messages
        return handler(active)

    monkeypatch.setattr(cm.SummarizationMiddleware, "wrap_model_call", parent)
    response = object()
    assert structured_summary.wrap_model_call(request, lambda active: response) is response
    assert request.state == before
    assert structured_summary._summary_goal.get() is None


@pytest.mark.parametrize("error_type", [TimeoutError, RuntimeError])
def test_summary_sync_bridge_resets_after_error(structured_summary, summary_request, monkeypatch, error_type):
    failure = error_type("模拟父类调用失败")

    def parent(self, request, handler):
        assert self._get_summary_inputs([])[0] == "开发检索系统"
        raise failure

    monkeypatch.setattr(cm.SummarizationMiddleware, "wrap_model_call", parent)
    with pytest.raises(error_type) as caught:
        structured_summary.wrap_model_call(summary_request(), lambda request: None)
    assert caught.value is failure
    assert structured_summary._summary_goal.get() is None


def test_summary_sync_bridge_restores_nested_goal(structured_summary, summary_request, monkeypatch):
    def parent(self, request, handler):
        goal = self._get_summary_inputs([])[0]
        if goal == "外层任务":
            inner = self.wrap_model_call(summary_request("内层任务"), handler)
            assert inner == "内层任务"
            assert self._get_summary_inputs([])[0] == "外层任务"
        return goal

    monkeypatch.setattr(cm.SummarizationMiddleware, "wrap_model_call", parent)
    assert structured_summary.wrap_model_call(summary_request("外层任务"), lambda request: None) == "外层任务"
    assert structured_summary._summary_goal.get() is None


def test_summary_bridge_isolates_threads(structured_summary, summary_request, monkeypatch):
    from threading import Barrier

    barrier = Barrier(2)

    def parent(self, request, handler):
        barrier.wait(timeout=5)
        return self._get_summary_inputs([])[0]

    monkeypatch.setattr(cm.SummarizationMiddleware, "wrap_model_call", parent)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(
            lambda goal: structured_summary.wrap_model_call(summary_request(goal), lambda request: None),
            ["任务甲", "任务乙"],
        ))
    assert results == ["任务甲", "任务乙"]
    assert structured_summary._summary_goal.get() is None


@pytest.mark.asyncio
async def test_summary_bridge_isolates_async_requests(structured_summary, summary_request, monkeypatch):
    import asyncio

    async def parent(self, request, handler):
        before = self._get_summary_inputs([])[0]
        await asyncio.sleep(0)
        assert self._get_summary_inputs([])[0] == before
        return before

    monkeypatch.setattr(cm.SummarizationMiddleware, "awrap_model_call", parent)
    results = await asyncio.gather(
        structured_summary.awrap_model_call(summary_request("任务甲"), None),
        structured_summary.awrap_model_call(summary_request("任务乙"), None),
    )
    assert results == ["任务甲", "任务乙"]
    assert structured_summary._summary_goal.get() is None


@pytest.mark.asyncio
@pytest.mark.parametrize("cancelled", [False, True])
async def test_summary_async_bridge_resets_after_failure(structured_summary, summary_request, monkeypatch, cancelled):
    import asyncio

    failure = asyncio.CancelledError() if cancelled else TimeoutError("模拟服务超时")

    async def parent(self, request, handler):
        assert self._get_summary_inputs([])[0] == "开发检索系统"
        raise failure

    monkeypatch.setattr(cm.SummarizationMiddleware, "awrap_model_call", parent)
    with pytest.raises(type(failure)) as caught:
        await structured_summary.awrap_model_call(summary_request(), None)
    assert caught.value is failure
    assert structured_summary._summary_goal.get() is None


@pytest.mark.parametrize("file_path", [None, "/conversation_history/thread.md"])
def test_summary_metadata_round_trip_survives_checkpoint_serialization(
    structured_summary, summary_request, summary_payload, monkeypatch, file_path,
):
    from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

    previous = cm.ContextSummary.model_validate(summary_payload)
    message = structured_summary._build_new_messages_with_path(previous.model_dump_json(), file_path)[0]
    assert message.additional_kwargs["lc_source"] == "summarization"
    assert message.additional_kwargs["context_summary"] == summary_payload
    if file_path is not None:
        assert file_path in message.content
    serializer = JsonPlusSerializer()
    restored = serializer.loads_typed(serializer.dumps_typed(message))
    older = [restored, HumanMessage(content="新增进展"), AIMessage(content="已记录")]
    before = deepcopy([item.model_dump() for item in older])

    def parent(self, request, handler):
        goal, actual_previous, remaining = self._get_summary_inputs(older)
        assert goal == summary_payload["original_goal"]
        assert actual_previous == previous
        assert remaining == older[1:]
        actual_previous.decisions.append("修改返回对象")
        assert restored.additional_kwargs["context_summary"] == summary_payload
        return "完成"

    monkeypatch.setattr(cm.SummarizationMiddleware, "wrap_model_call", parent)
    assert structured_summary.wrap_model_call(summary_request(), None) == "完成"
    assert [item.model_dump() for item in older] == before


def test_summary_bridge_preserves_legacy_summary_text(structured_summary, summary_request, monkeypatch):
    legacy = HumanMessage(content="旧版纯文本摘要", additional_kwargs={"lc_source": "summarization"})
    older = [legacy, HumanMessage(content="新增进展")]

    def parent(self, request, handler):
        goal, previous, remaining = self._get_summary_inputs(older)
        assert goal == "开发检索系统"
        assert previous is None
        assert remaining == older and remaining is not older
        return "完成"

    monkeypatch.setattr(cm.SummarizationMiddleware, "wrap_model_call", parent)
    structured_summary.wrap_model_call(summary_request(), None)


@pytest.mark.parametrize("payload", [None, {"original_goal": "缺失栏目"}])
def test_summary_bridge_rejects_invalid_metadata(structured_summary, summary_request, monkeypatch, payload):
    summary = HumanMessage(content="摘要", additional_kwargs={"lc_source": "summarization", "context_summary": payload})

    def parent(self, request, handler):
        return self._get_summary_inputs([summary])

    monkeypatch.setattr(cm.SummarizationMiddleware, "wrap_model_call", parent)
    with pytest.raises(ValidationError):
        structured_summary.wrap_model_call(summary_request(), None)
    assert structured_summary._summary_goal.get() is None


def test_summary_bridge_rejects_mismatching_goal(structured_summary, summary_request, summary_payload, monkeypatch):
    other = cm.ContextSummary.model_validate({**summary_payload, "original_goal": "另一个任务"})
    message = structured_summary._build_new_messages_with_path(other.model_dump_json(), None)[0]

    def parent(self, request, handler):
        return self._get_summary_inputs([message])

    monkeypatch.setattr(cm.SummarizationMiddleware, "wrap_model_call", parent)
    with pytest.raises(ValueError, match="原始任务不一致"):
        structured_summary.wrap_model_call(summary_request(), None)
    assert structured_summary._summary_goal.get() is None


def test_summary_message_rejects_unstructured_output(structured_summary):
    with pytest.raises(ValidationError):
        structured_summary._build_new_messages_with_path("模型返回的普通文本", None)


def test_summary_bridge_rejects_missing_working_memory(structured_summary, summary_request):
    request = summary_request().override(state={"messages": []})
    with pytest.raises(ValidationError):
        structured_summary.wrap_model_call(request, None)
    assert structured_summary._summary_goal.get() is None


@pytest.mark.asyncio
async def test_summary_bridge_runs_through_parent_and_reopened_checkpoint(tmp_path, summary_payload, monkeypatch):
    from deepagents.backends import StateBackend
    from deepagents.middleware.filesystem import FilesystemMiddleware
    from langchain.agents import create_agent
    from app.memory.middleware import WorkingMemoryMiddleware

    # 使用真实摘要生成函数，模型替身通过工具调用返回符合 schema 的数据。
    model = RecordingModel(responses=[
        AIMessage(content="", tool_calls=[{
            "name": "ContextSummary", "args": summary_payload,
            "id": "checkpoint-summary", "type": "tool_call",
        }]),
        AIMessage(content="本轮回答"),
    ], profile={"max_input_tokens": 1000})
    summary = cm.StructuredSummaryMiddleware(model, backend=StateBackend())
    monkeypatch.setattr(summary._lc_helper, "token_counter", lambda messages, **kwargs: 1000)

    def graph(saver):
        return create_agent(
            model=model,
            middleware=[WorkingMemoryMiddleware(), FilesystemMiddleware(backend=StateBackend()), summary],
            checkpointer=saver,
            context_schema=WorkingMemoryContext,
        )

    context = WorkingMemoryContext(user_id="u", project_id="p", thread_id="summary-bridge", initial_goal="开发检索系统")
    config = {"configurable": {"thread_id": context.thread_id}}
    messages = [message for turn in range(6) for message in (
        HumanMessage(content=f"第{turn + 1}轮问题"), AIMessage(content=f"第{turn + 1}轮回答"),
    )]
    path = tmp_path / "summary.sqlite"
    async with open_checkpointer(path) as saver:
        agent = graph(saver)
        first = await agent.ainvoke({"messages": messages}, config, context=context)
        event = (await agent.aget_state(config)).values["_summarization_event"]
    assert len(model.seen) == 2
    first_input = json.loads(model.seen[0][-1].content)
    assert first_input["original_goal"] == "开发检索系统"
    assert first_input["previous_summary"] is None
    assert first_input["messages"] == [message.model_dump(mode="json") for message in messages[:4]]
    assert event["cutoff_index"] == 4
    assert event["summary_message"].additional_kwargs["context_summary"] == summary_payload
    assert event["file_path"] in first["files"]
    assert "第1轮问题" in first["files"][event["file_path"]]["content"]
    assert summary._summary_goal.get() is None

    # 续聊继续使用检查点目标，并将上一份摘要与新历史分别传入，避免重复。
    continuation = context.model_copy(update={"initial_goal": "本次追问"})
    async with open_checkpointer(path) as saver:
        agent = graph(saver)
        await agent.ainvoke(
            {"messages": [HumanMessage(content="新增进展")]}, config, context=continuation,
        )
        second_event = (await agent.aget_state(config)).values["_summarization_event"]
    assert len(model.seen) == 4
    second_input = json.loads(model.seen[2][-1].content)
    assert second_input["original_goal"] == "开发检索系统"
    assert second_input["previous_summary"] == summary_payload
    assert [message["content"] for message in second_input["messages"]] == ["第3轮问题", "第3轮回答"]
    assert second_event["cutoff_index"] == 6
    assert summary._summary_goal.get() is None


class DeepSeekRecordingModel(RecordingModel):
    """模型替身声明相同模型标识，以验证公开 HarnessProfile 的实际接入。"""

    model_name: str = "deepseek-v4-flash"

    def _get_ls_params(self, stop=None, **kwargs):
        return {**super()._get_ls_params(stop=stop, **kwargs), "ls_provider": "deepseek"}


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
async def test_main_factory_installs_one_structured_summary_and_uses_separate_model(
    summary_payload, monkeypatch, use_async,
):
    import deepagents.graph as deep_graph
    from langgraph.checkpoint.memory import InMemorySaver
    from app.agent import factory

    main_model = DeepSeekRecordingModel(responses=[AIMessage(
        content="主模型回答",
        usage_metadata={"input_tokens": 100, "output_tokens": 20, "total_tokens": 120},
        response_metadata={"token_usage": {"prompt_cache_hit_tokens": 40}},
    )], profile={"max_input_tokens": 1000000})
    summary_model = RecordingModel(responses=[AIMessage(content="", tool_calls=[{
        "name": "ContextSummary", "args": summary_payload, "id": "factory-summary", "type": "tool_call",
    }])], profile={"max_input_tokens": 1000})
    monkeypatch.setattr(factory, "model", main_model)
    monkeypatch.setattr(factory, "memory_judge_model", summary_model)
    events = []
    monkeypatch.setattr(cm.monitor, "_emit", lambda event, message, data=None: events.append((event, data)))
    original_create = deep_graph.create_agent
    stacks = []

    def record_stack(*args, **kwargs):
        stacks.append(kwargs["middleware"])
        return original_create(*args, **kwargs)

    monkeypatch.setattr(deep_graph, "create_agent", record_stack)
    saver = InMemorySaver()
    graph = factory.create_main_agent(saver)
    own = [entry for entry in stacks[-1] if isinstance(entry, cm.StructuredSummaryMiddleware)]
    assert len(own) == 1
    assert all(entry.name != "SummarizationMiddleware" for entry in stacks[-1])
    assert own[0].model is summary_model
    assert own[0]._fallback is not None
    context = WorkingMemoryContext(user_id="u", project_id="p", thread_id="factory-summary", initial_goal="开发检索系统")
    config = {"configurable": {"thread_id": context.thread_id}}
    history = [message for turn in range(6) for message in (
        HumanMessage(content=f"问题{turn}"), AIMessage(content=f"回答{turn}"),
    )]
    if use_async:
        result = await graph.ainvoke({"messages": history}, config, context=context)
        event = (await graph.aget_state(config)).values["_summarization_event"]
    else:
        result = graph.invoke({"messages": history}, config, context=context)
        event = graph.get_state(config).values["_summarization_event"]
    assert result["messages"][-1].content == "主模型回答"
    assert event["cutoff_index"] == 4
    assert event["summary_message"].additional_kwargs["context_summary"] == summary_payload
    assert len(main_model.seen) == len(summary_model.seen) == 1
    usage_events = [data for event_name, data in events if event_name == "context_usage"]
    assert len(usage_events) == 1
    usage = usage_events[0]
    assert usage["agent_scope"] == "main"
    actual_events = [data for event_name, data in events if event_name == "model_usage"]
    assert len(actual_events) == 1
    assert actual_events[0]["call_id"] == usage["call_id"]
    assert actual_events[0]["actual"] == {
        "input_tokens": 100, "output_tokens": 20, "total_tokens": 120,
        "cached_input_tokens": 40, "cache_hit_ratio": 0.4,
    }
    assert usage["estimated_before"]["older_tokens"] > 0
    assert usage["estimated_input"]["older_tokens"] == 0
    assert usage["estimated_input"]["summary_tokens"] > 0
    assert usage["estimated_input"]["tool_schema_tokens"] > 0
    assert usage["estimated_input"]["system_tokens"] > 0
    assert usage["estimated_input"]["working_memory_tokens"] > 0
    assert usage["estimated_tokens_saved"] == (
        usage["estimated_before"]["total_tokens"] - usage["estimated_input"]["total_tokens"]
    )
    real_humans = [message for message in main_model.seen[0] if isinstance(message, HumanMessage)
                   and message.additional_kwargs.get("lc_source") not in {"summarization", *WORKING_MEMORY_MESSAGE_SOURCES}]
    assert [message.content for message in real_humans] == [f"问题{turn}" for turn in range(2, 6)]
    factory.create_main_agent(InMemorySaver())
    next_own = [entry for entry in stacks[-1] if isinstance(entry, cm.StructuredSummaryMiddleware)]
    assert len(next_own) == 1 and next_own[0] is not own[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
async def test_profile_middleware_delegates_subagents_to_native_summary(summary_payload, monkeypatch, use_async):
    from deepagents.backends import StateBackend
    from deepagents.middleware.summarization import create_summarization_middleware
    from langchain.agents.middleware.types import ModelRequest, ModelResponse

    model = RecordingModel(responses=[AIMessage(content="未使用")], profile={"max_input_tokens": 1000})
    fallback = create_summarization_middleware(model, StateBackend())
    wrapper = cm.StructuredSummaryMiddleware(model, backend=StateBackend(), fallback=fallback)
    request = ModelRequest(model=model, messages=[HumanMessage(content="子任务")])
    response = ModelResponse(result=[AIMessage(content="原有子 Agent 摘要流程")])
    seen = []

    def sync_call(active, handler):
        seen.append(active)
        return response

    async def async_call(active, handler):
        seen.append(active)
        return response

    monkeypatch.setattr(fallback, "wrap_model_call", sync_call)
    monkeypatch.setattr(fallback, "awrap_model_call", async_call)
    if use_async:
        actual = await wrapper.awrap_model_call(request, None)
    else:
        actual = wrapper.wrap_model_call(request, None)
    assert actual is response
    assert seen == [request]
    assert wrapper._summary_goal.get() is None
    request = request.override(state={"working_memory": {"goal": "损坏的主 Agent 状态"}})
    with pytest.raises(ValidationError):
        if use_async:
            await wrapper.awrap_model_call(request, None)
        else:
            wrapper.wrap_model_call(request, None)


@pytest.mark.parametrize("response", [AIMessage(content="未返回结构化数据"), AIMessage(content="", tool_calls=[{
    "name": "ContextSummary", "args": {"original_goal": "缺失其他字段"}, "id": "bad-sync", "type": "tool_call",
}])])
def test_sync_summary_preserves_output_validation(response):
    model = RecordingModel(responses=[response])
    expected = OutputParserException if not response.tool_calls else ValidationError
    with pytest.raises(expected):
        cm.summarize_context_sync(model, [HumanMessage(content="进展")], original_goal="开发检索系统")


def test_context_usage_monitor_counts_effective_history_after_previous_summary(
    structured_summary, summary_request, summary_payload, monkeypatch,
):
    previous = cm.ContextSummary.model_validate(summary_payload)
    summary_message = structured_summary._build_new_messages_with_path(previous.model_dump_json(), None)[0]
    archived = HumanMessage(content="已覆盖的旧历史" * 10000)
    recent = HumanMessage(content="近期问题")
    request = summary_request().override(
        messages=[archived, recent],
        system_message=SystemMessage(content="系统规则"),
        state={"working_memory": summary_request().state["working_memory"], "_summarization_event": {
            "cutoff_index": 1, "summary_message": summary_message, "file_path": None,
        }},
    )
    actual = request.override(messages=[summary_message, recent])
    events = []
    monkeypatch.setattr(cm.monitor, "_emit", lambda event, message, data=None: events.append((event, data)))
    structured_summary._report_context_usage(request, actual)
    assert len(events) == 1
    event, data = events[0]
    assert event == "context_usage"
    assert data["estimated_before"] == data["estimated_input"]
    assert data["estimated_tokens_saved"] == 0
    assert data["estimated_input"]["total_tokens"] < 1000
    assert archived.content not in json.dumps(data, ensure_ascii=False)


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
async def test_context_usage_monitor_failure_preserves_model_call(
    structured_summary, summary_request, monkeypatch, use_async,
):
    from langchain.agents.middleware.types import ModelResponse

    response = ModelResponse(result=[AIMessage(content="回答")])
    calls = []

    def fail_report(*args, **kwargs):
        raise RuntimeError("模拟监控上报失败")

    monkeypatch.setattr(cm.monitor, "_emit", fail_report)

    def sync_parent(self, request, handler):
        return handler(request)

    async def async_parent(self, request, handler):
        return await handler(request)

    def sync_handler(request):
        calls.append(request)
        return response

    async def async_handler(request):
        calls.append(request)
        return response

    monkeypatch.setattr(cm.SummarizationMiddleware, "wrap_model_call", sync_parent)
    monkeypatch.setattr(cm.SummarizationMiddleware, "awrap_model_call", async_parent)
    request = summary_request()
    if use_async:
        actual = await structured_summary.awrap_model_call(request, async_handler)
    else:
        actual = structured_summary.wrap_model_call(request, sync_handler)
    assert actual is response
    assert calls == [request]
    assert structured_summary._summary_goal.get() is None


@pytest.mark.parametrize("raw,expected", [
    ({"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120, "prompt_cache_hit_tokens": 40},
     {"input_tokens": 100, "output_tokens": 20, "total_tokens": 120, "cached_input_tokens": 40, "cache_hit_ratio": 0.4}),
    ({"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120, "prompt_tokens_details": {"cached_tokens": 0}},
     {"input_tokens": 100, "output_tokens": 20, "total_tokens": 120, "cached_input_tokens": 0, "cache_hit_ratio": 0.0}),
    ({"prompt_tokens": 100},
     {"input_tokens": 100, "output_tokens": None, "total_tokens": None, "cached_input_tokens": None, "cache_hit_ratio": None}),
    ({"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "prompt_cache_hit_tokens": 0},
     {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "cached_input_tokens": 0, "cache_hit_ratio": None}),
    ({"prompt_tokens": 100, "prompt_cache_hit_tokens": 150},
     {"input_tokens": 100, "output_tokens": None, "total_tokens": None, "cached_input_tokens": 150, "cache_hit_ratio": None}),
    ({},
     {"input_tokens": None, "output_tokens": None, "total_tokens": None, "cached_input_tokens": None, "cache_hit_ratio": None}),
    (None,
     {"input_tokens": None, "output_tokens": None, "total_tokens": None, "cached_input_tokens": None, "cache_hit_ratio": None}),
])
def test_actual_usage_reads_provider_fields_and_preserves_unknown(raw, expected):
    message = AIMessage(content="回答", response_metadata={"token_usage": raw})
    before = deepcopy(message.model_dump())
    assert cm.extract_model_usage(message) == expected
    assert message.model_dump() == before


def test_actual_usage_prefers_normalized_fields_and_keeps_explicit_zero():
    message = AIMessage(
        content="回答",
        usage_metadata={
            "input_tokens": 100, "output_tokens": 20, "total_tokens": 120,
            "input_token_details": {"cache_read": 0},
        },
        response_metadata={"token_usage": {
            "prompt_tokens": 999, "completion_tokens": 999, "total_tokens": 1998,
            "prompt_cache_hit_tokens": 80,
        }},
    )
    assert cm.extract_model_usage(message) == {
        "input_tokens": 100, "output_tokens": 20, "total_tokens": 120,
        "cached_input_tokens": 0, "cache_hit_ratio": 0.0,
    }


@pytest.mark.parametrize("invalid", [True, -1, "100", 1.5])
def test_actual_usage_rejects_invalid_counts(invalid):
    usage = {key: invalid for key in ["prompt_tokens", "completion_tokens", "total_tokens", "prompt_cache_hit_tokens"]}
    actual = cm.extract_model_usage(AIMessage(content="回答", response_metadata={"token_usage": usage}))
    assert all(value is None for value in actual.values())


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize("response_kind", ["message", "model_response", "extended"])
async def test_actual_usage_monitor_preserves_response_and_correlates_events(
    structured_summary, summary_request, monkeypatch, use_async, response_kind,
):
    from langchain.agents.middleware.types import ExtendedModelResponse, ModelResponse
    from langgraph.types import Command

    message = AIMessage(content="回答", usage_metadata={
        "input_tokens": 100, "output_tokens": 20, "total_tokens": 120,
        "input_token_details": {"cache_read": 40},
    })
    response = message
    if response_kind != "message":
        response = ModelResponse(result=[message, tool_result(content="附加工具消息")])
    if response_kind == "extended":
        response = ExtendedModelResponse(model_response=response, command=Command(update={"example": True}))
    events = []
    monkeypatch.setattr(cm.monitor, "_emit", lambda event, text, data=None: events.append((event, data)))

    def sync_parent(self, request, handler):
        return handler(request)

    async def async_parent(self, request, handler):
        return await handler(request)

    def sync_handler(request):
        return response

    async def async_handler(request):
        return response

    monkeypatch.setattr(cm.SummarizationMiddleware, "wrap_model_call", sync_parent)
    monkeypatch.setattr(cm.SummarizationMiddleware, "awrap_model_call", async_parent)
    request = summary_request()
    if use_async:
        result = await structured_summary.awrap_model_call(request, async_handler)
    else:
        result = structured_summary.wrap_model_call(request, sync_handler)
    assert result is response
    assert [name for name, _ in events] == ["context_usage", "model_usage"]
    before, actual = [data for _, data in events]
    assert before["call_id"] and actual["call_id"] == before["call_id"]
    assert actual["agent_scope"] == "main"
    assert actual["actual"] == {
        "input_tokens": 100, "output_tokens": 20, "total_tokens": 120,
        "cached_input_tokens": 40, "cache_hit_ratio": 0.4,
    }
    assert structured_summary._summary_goal.get() is None


@pytest.mark.asyncio
async def test_progress_note_uses_builtin_tools_and_survives_reopen(tmp_path, monkeypatch):
    from app.agent import factory

    content = "# 进度\n\n目标：完善检索系统\n决策：Redis\n约定：中文注释\n"
    context = WorkingMemoryContext(user_id="u", project_id="p", thread_id="progress-note", initial_goal="完善检索系统")
    config = {"configurable": {"thread_id": context.thread_id}, "recursion_limit": 100}
    writer = RecordingModel(responses=[
        AIMessage(content="", tool_calls=[{
            "name": "write_file", "args": {"file_path": "/progress.md", "content": content},
            "id": "progress-write", "type": "tool_call",
        }]),
        AIMessage(content="进度已记录"),
    ])
    monkeypatch.setattr(factory, "model", writer)
    path = tmp_path / "progress.sqlite"
    async with open_checkpointer(path) as saver:
        graph = factory.create_main_agent(saver)
        state = await graph.ainvoke({"messages": [HumanMessage(content="记录进度")]}, config, context=context)
    assert state["files"]["/progress.md"]["content"] == content
    system = next(message for message in writer.seen[0] if isinstance(message, SystemMessage))
    assert cm.PROGRESS_NOTE_INSTRUCTIONS in system.text
    assert any(isinstance(message, ToolMessage) and message.tool_call_id == "progress-write" and message.status == "success"
               for message in state["messages"])

    reader = RecordingModel(responses=[
        AIMessage(content="", tool_calls=[{
            "name": "read_file", "args": {"file_path": "/progress.md"},
            "id": "progress-read", "type": "tool_call",
        }]),
        AIMessage(content="", tool_calls=[{
            "name": "edit_file", "args": {
                "file_path": "/progress.md", "old_string": "决策：Redis", "new_string": "决策：PostgreSQL",
            },
            "id": "progress-edit", "type": "tool_call",
        }]),
        AIMessage(content="进度已更新"),
    ])
    monkeypatch.setattr(factory, "model", reader)
    async with open_checkpointer(path) as saver:
        graph = factory.create_main_agent(saver)
        state = await graph.ainvoke({"messages": [HumanMessage(content="读取进度并更新决定")]}, config, context=context)
        other = await graph.aget_state({"configurable": {"thread_id": "another-progress-note"}})
    results = {message.tool_call_id: message for message in state["messages"] if isinstance(message, ToolMessage)}
    assert "决策：Redis" in results["progress-read"].content
    assert results["progress-read"].status == results["progress-edit"].status == "success"
    assert state["files"]["/progress.md"]["content"] == content.replace("决策：Redis", "决策：PostgreSQL")
    assert "/progress.md" not in other.values.get("files", {})


@pytest.mark.asyncio
async def test_fixed_prefix_and_goal_survive_working_memory_update(tmp_path, monkeypatch):
    from app.agent import factory
    from langchain_core.utils.function_calling import convert_to_openai_tool

    model = DeepSeekRecordingModel(responses=[AIMessage(content="收到")], profile={"max_input_tokens": 1000000})
    monkeypatch.setattr(factory, "model", model)
    monkeypatch.setattr(factory, "memory_judge_model", model)
    tool_schemas = []

    def bind(self, tools, **kwargs):
        tool_schemas.append(json.dumps([convert_to_openai_tool(tool) for tool in tools], ensure_ascii=False))
        return self

    monkeypatch.setattr(DeepSeekRecordingModel, "bind_tools", bind)
    context = WorkingMemoryContext(user_id="u", project_id="p", thread_id="fixed-prefix", initial_goal="完成检索集成")
    config = {"configurable": {"thread_id": context.thread_id}, "recursion_limit": 100}
    async with open_checkpointer(tmp_path / "fixed.sqlite") as saver:
        graph = factory.create_main_agent(saver)
        first = await graph.ainvoke({"messages": [HumanMessage(content="步骤一")]}, config, context=context)
        memory = {**first["working_memory"], "summary": "检索已接通", "constraints": ["中文注释"]}
        await graph.aupdate_state(config, {"working_memory": memory})
        second = await graph.ainvoke({"messages": [HumanMessage(content="步骤二")]}, config, context=context.model_copy(update={"initial_goal": "新的追问"}))
    assert len(model.seen) == 2
    systems = [next(message for message in request if isinstance(message, SystemMessage)) for request in model.seen]
    assert json.dumps(systems[0].content, ensure_ascii=False).encode() == json.dumps(systems[1].content, ensure_ascii=False).encode()
    goals = [next(message for message in request if message.additional_kwargs.get("lc_source") == "working_memory_goal") for request in model.seen]
    assert goals[0].content == goals[1].content == json.dumps({"original_goal": context.initial_goal}, ensure_ascii=False)
    assert model.seen[1][1].additional_kwargs["lc_source"] == "working_memory_goal"
    dynamic = next(message for message in model.seen[1] if message.additional_kwargs.get("lc_source") == "working_memory_context")
    assert json.loads(dynamic.content)["summary"] == "检索已接通"
    assert "检索已接通" not in systems[1].text
    assert model.seen[1][-2] is dynamic and model.seen[1][-1].content == "步骤二"
    assert tool_schemas and all(schema == tool_schemas[0] for schema in tool_schemas)
    assert all(message.additional_kwargs.get("lc_source") not in WORKING_MEMORY_MESSAGE_SOURCES for message in second["messages"])


@pytest.mark.asyncio
async def test_deferred_context_preserves_tool_cycle_and_uses_latest_memory(tmp_path, monkeypatch):
    from app.agent import factory

    model = DeepSeekRecordingModel(responses=[
        AIMessage(content="", additional_kwargs={"reasoning_content": "更新已确认的进度"}, tool_calls=[{
            "name": "update_working_memory", "args": {"updates": {"summary": "检索已接通"}},
            "id": "prefix-update", "type": "tool_call",
        }]),
        AIMessage(content="更新完成"),
    ], profile={"max_input_tokens": 1000000})
    monkeypatch.setattr(factory, "model", model)
    monkeypatch.setattr(factory, "memory_judge_model", model)
    context = WorkingMemoryContext(user_id="u", project_id="p", thread_id="fixed-tool-cycle", initial_goal="完成检索集成")
    async with open_checkpointer(tmp_path / "cycle.sqlite") as saver:
        state = await factory.create_main_agent(saver).ainvoke(
            {"messages": [HumanMessage(content="更新进度")]},
            {"configurable": {"thread_id": context.thread_id}, "recursion_limit": 100}, context=context,
        )
    assert len(model.seen) == 2
    actual = model.seen[1]
    assert isinstance(actual[-1], ToolMessage) and actual[-1].tool_call_id == "prefix-update"
    assert isinstance(actual[-2], AIMessage) and actual[-2].tool_calls[0]["id"] == "prefix-update"
    assert actual[-2].additional_kwargs["reasoning_content"] == "更新已确认的进度"
    dynamic = next(message for message in actual if message.additional_kwargs.get("lc_source") == "working_memory_context")
    assert json.loads(dynamic.content)["summary"] == "检索已接通"
    assert actual.index(dynamic) < next(index for index, message in enumerate(actual) if isinstance(message, HumanMessage) and message.content == "更新进度")
    assert state["working_memory"]["summary"] == "检索已接通"


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
async def test_deferred_context_is_counted_before_threshold_and_after_projection(
    structured_summary, summary_request, monkeypatch, use_async,
):
    from langchain_core.messages.utils import count_tokens_approximately
    from langchain.agents.middleware.types import ModelResponse

    request = WorkingMemoryMiddleware(defer_context=True)._with_memory(summary_request())
    before = deepcopy(request.messages)
    captured = []
    events = []
    monkeypatch.setattr(cm.monitor, "_emit", lambda event, text, data=None: events.append((event, data)))

    def inspect_input(self, active):
        assert active.messages == before
        count = self.token_counter([active.system_message, *active.messages], tools=active.tools)
        expected = count_tokens_approximately([active.system_message, *active.messages, *build_working_memory_messages(
            cm.WorkingMemory.model_validate(active.state["working_memory"])
        )], tools=active.tools)
        assert count == expected
        captured.append(count)

    def parent(self, active, handler):
        inspect_input(self, active)
        return handler(active)

    async def aparent(self, active, handler):
        inspect_input(self, active)
        return await handler(active)

    def handler(active):
        assert sum(message.additional_kwargs.get("lc_source") in WORKING_MEMORY_MESSAGE_SOURCES for message in active.messages) == 2
        assert self_count(active) == captured[-1]
        return ModelResponse(result=[AIMessage(content="完成")])

    def self_count(active):
        return count_tokens_approximately([active.system_message, *active.messages], tools=active.tools)

    async def ahandler(active):
        return handler(active)

    monkeypatch.setattr(cm.SummarizationMiddleware, "wrap_model_call", parent)
    monkeypatch.setattr(cm.SummarizationMiddleware, "awrap_model_call", aparent)
    if use_async:
        await structured_summary.awrap_model_call(request, ahandler)
    else:
        structured_summary.wrap_model_call(request, handler)
    usage = next(data for event, data in events if event == "context_usage")
    assert usage["estimated_input"]["working_memory_tokens"] > 0
    assert usage["estimated_before"]["total_tokens"] == usage["estimated_input"]["total_tokens"] == captured[-1]
    assert usage["estimated_input"]["older_tokens"] == 0
    assert request.messages == before
    assert structured_summary._request_memory_messages.get() == ()
