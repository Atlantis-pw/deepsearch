"""验证服务恢复和主、子 Agent 执行预算，外部服务使用本地替身。"""

from copy import deepcopy
import json

from langchain.agents import create_agent
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from pydantic import Field
import pytest
from requests import Response
from requests.exceptions import HTTPError, SSLError
from tavily.errors import BadRequestError, InvalidAPIKeyError, TimeoutError as TavilyTimeoutError, UsageLimitExceededError

from app.agent.recovery import format_search_failure
from app.agent.subagents.network_search_agent import search_retry_middleware
from app.tools import tavily_tool


class RecordingModel(FakeMessagesListChatModel):
    seen: list = Field(default_factory=list)

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.seen.append(deepcopy(messages))
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize("case,expected_calls,expected_status", [
    ("timeout-then-success", 2, "success"),
    ("always-timeout", 3, "error"),
    ("http503", 3, "error"),
    ("http401", 1, "error"),
    ("invalid-key", 1, "error"),
    ("quota", 1, "error"),
    ("bad-request", 1, "error"),
    ("ssl", 1, "error"),
    ("unknown", 1, "error"),
])
async def test_search_retry_and_safe_feedback_reach_model(
    mode, case, expected_calls, expected_status, monkeypatch,
):
    calls = []
    secret = "test-only-secret-that-must-not-reach-model"

    def search(**kwargs):
        calls.append(kwargs)
        if case == "timeout-then-success" and len(calls) > 1:
            return {"results": [{"title": "离线测试网页", "url": "https://example.test"}]}
        if case in {"always-timeout", "timeout-then-success"}:
            raise TavilyTimeoutError(1)
        if case in {"http503", "http401"}:
            response = Response()
            response.status_code = 503 if case == "http503" else 401
            raise HTTPError(secret, response=response)
        errors = {
            "invalid-key": InvalidAPIKeyError,
            "quota": UsageLimitExceededError,
            "bad-request": BadRequestError,
            "ssl": SSLError,
            "unknown": RuntimeError,
        }
        raise errors[case](secret)

    monkeypatch.setattr(tavily_tool.tavily_client, "search", search)
    # 验证次数和反馈时跳过等待；生产配置保留指数退避和随机抖动。
    monkeypatch.setattr(search_retry_middleware, "initial_delay", 0)
    model = RecordingModel(responses=[
        AIMessage(content="", tool_calls=[{
            "name": "internet_search", "args": {"query": "离线测试问题"},
            "id": "search-call", "type": "tool_call",
        }]),
        AIMessage(content="已收到搜索反馈"),
    ])
    graph = create_agent(model=model, tools=[tavily_tool.internet_search], middleware=[search_retry_middleware])
    graph_input = {"messages": [HumanMessage(content="请搜索")]}
    if mode == "async":
        result = await graph.ainvoke(graph_input)
    else:
        result = graph.invoke(graph_input)
    assert len(calls) == expected_calls
    assert all(call["query"] == "离线测试问题" for call in calls)
    feedback = next(message for message in result["messages"] if isinstance(message, ToolMessage))
    assert feedback.tool_call_id == "search-call"
    assert feedback.name == "internet_search"
    assert feedback.status == expected_status
    assert secret not in str(feedback.content)
    assert any(isinstance(message, ToolMessage) and message.status == expected_status for message in model.seen[-1])
    if expected_status == "error":
        assert json.loads(feedback.content)["status"] == "error"
    else:
        assert "离线测试网页" in feedback.content


def test_failure_formatter_keeps_only_safe_exception_metadata():
    content = format_search_failure(HTTPError("https://example.test?token=test-secret"))
    assert "test-secret" not in content
    assert json.loads(content)["error_type"] == "HTTPError"


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize("failure,expected_requests", [("timeout", 9), ("invalid-key", 3), ("success", 3)])
async def test_configured_network_agent_bounds_repeated_searches(mode, failure, expected_requests, monkeypatch):
    from app.agent.subagents import network_search_agent as network

    requests = []

    def search(**kwargs):
        requests.append(kwargs)
        if failure == "timeout":
            raise TavilyTimeoutError(1)
        if failure == "invalid-key":
            raise InvalidAPIKeyError("test-only-secret")
        return {"results": []}

    responses = [AIMessage(content="", tool_calls=[{
        "name": "internet_search", "args": {"query": f"问题{index}"},
        "id": f"search-{index}", "type": "tool_call",
    }]) for index in range(5)]
    model = RecordingModel(responses=responses)
    # 替换模型绑定结果，直接执行项目已经组装好的网络子 Agent，覆盖实际接线。
    monkeypatch.setattr(type(network.model), "bind_tools", lambda *args, **kwargs: model)
    monkeypatch.setattr(tavily_tool.tavily_client, "search", search)
    monkeypatch.setattr(network.search_retry_middleware, "initial_delay", 0)
    monkeypatch.setattr(tavily_tool.monitor, "report_tool", lambda *args, **kwargs: None)
    graph_input = {"messages": [HumanMessage(content="持续搜索，验收执行预算")]}
    if mode == "async":
        result = await network.network_search_agent_.ainvoke(graph_input)
    else:
        result = network.network_search_agent_.invoke(graph_input)

    assert len(requests) == expected_requests
    assert len(model.seen) == 5
    assert {request["query"] for request in requests} == {"问题0", "问题1", "问题2"}
    blocked = [message for message in result["messages"]
               if isinstance(message, ToolMessage) and "Tool call limit exceeded" in str(message.content)]
    assert {message.tool_call_id for message in blocked} == {"search-3", "search-4"}
    assert all(message.status == "error" for message in blocked)
    assert "Model call limits exceeded" in result["messages"][-1].content


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_parallel_searches_keep_tool_message_pairs_and_stop_at_budget(mode, monkeypatch):
    from app.agent.subagents import network_search_agent as network

    requests = []

    def search(**kwargs):
        requests.append(kwargs)
        raise TavilyTimeoutError(1)

    model = RecordingModel(responses=[
        AIMessage(content="", tool_calls=[{
            "name": "internet_search", "args": {"query": f"并行问题{index}"},
            "id": f"parallel-{index}", "type": "tool_call",
        } for index in range(5)]),
        AIMessage(content="已收到预算限制和检索失败反馈"),
    ])
    monkeypatch.setattr(type(network.model), "bind_tools", lambda *args, **kwargs: model)
    monkeypatch.setattr(tavily_tool.tavily_client, "search", search)
    monkeypatch.setattr(network.search_retry_middleware, "initial_delay", 0)
    monkeypatch.setattr(tavily_tool.monitor, "report_tool", lambda *args, **kwargs: None)
    graph_input = {"messages": [HumanMessage(content="并行搜索预算验收")]}
    if mode == "async":
        result = await network.network_search_agent_.ainvoke(graph_input)
    else:
        result = network.network_search_agent_.invoke(graph_input)
    assert len(requests) == 9
    assert {request["query"] for request in requests} == {"并行问题0", "并行问题1", "并行问题2"}
    feedback = [message for message in result["messages"] if isinstance(message, ToolMessage)]
    assert len(feedback) == 5
    assert {message.tool_call_id for message in feedback} == {f"parallel-{index}" for index in range(5)}
    assert all(message.status == "error" for message in feedback)
    assert len(model.seen) == 2
    assert result["messages"][-1].content == "已收到预算限制和检索失败反馈"


@pytest.mark.asyncio
async def test_new_network_agent_invocation_gets_independent_budget(monkeypatch):
    from app.agent.subagents import network_search_agent as network

    requests = []

    def search(**kwargs):
        requests.append(kwargs)
        raise TavilyTimeoutError(1)

    model = RecordingModel(responses=[AIMessage(content="", tool_calls=[{
        "name": "internet_search", "args": {"query": "每次执行单独计数"},
        "id": f"search-{index}", "type": "tool_call",
    }]) for index in range(5)])
    monkeypatch.setattr(type(network.model), "bind_tools", lambda *args, **kwargs: model)
    monkeypatch.setattr(tavily_tool.tavily_client, "search", search)
    monkeypatch.setattr(network.search_retry_middleware, "initial_delay", 0)
    monkeypatch.setattr(tavily_tool.monitor, "report_tool", lambda *args, **kwargs: None)
    for run_number in range(2):
        result = await network.network_search_agent_.ainvoke({
            "messages": [HumanMessage(content=f"第{run_number + 1}次执行")],
        })
        assert "Model call limits exceeded" in result["messages"][-1].content
        assert len(requests) == (run_number + 1) * 9
        assert len(model.seen) == (run_number + 1) * 5


@pytest.mark.asyncio
async def test_main_agent_delegation_and_model_budgets_reset_per_invocation(tmp_path, monkeypatch):
    from deepagents import CompiledSubAgent
    from langchain_core.runnables import RunnableLambda
    from app.agent import factory
    from app.memory.checkpointer import open_checkpointer
    from app.memory.state import WorkingMemoryContext

    delegated = []

    def child(state):
        delegated.append(state["messages"][-1].content)
        return {"messages": [AIMessage(content="子任务完成")]}

    subagent = CompiledSubAgent(name="budget-child", description="本地预算验收子任务", runnable=RunnableLambda(child))
    monkeypatch.setattr(factory, "network_search_agent", subagent)
    model = RecordingModel(responses=[AIMessage(content="占位")])
    monkeypatch.setattr(factory, "model", model)
    context = WorkingMemoryContext(user_id="u1", project_id="p1", thread_id="main-budget", initial_goal="验收主 Agent 预算")
    config = {"configurable": {"thread_id": context.thread_id}}
    async with open_checkpointer(tmp_path / "budget.sqlite") as saver:
        graph = factory.create_main_agent(saver)
        for run_number in range(2):
            # 每轮使用独立消息和工具调用标识，保持检查点中的协议配对完整。
            model.responses = [AIMessage(content="", tool_calls=[{
                "name": "task", "args": {"subagent_type": "budget-child", "description": f"第{run_number}轮任务{index}"},
                "id": f"task-{run_number}-{index}", "type": "tool_call",
            }]) for index in range(8)]
            model.i = 0
            result = await graph.ainvoke(
                {"messages": [HumanMessage(content=f"第{run_number}轮持续委派")]}, config, context=context,
            )
            assert len(delegated) == (run_number + 1) * 4
            assert len(model.seen) == (run_number + 1) * 8
            blocked = [message for message in result["messages"]
                       if isinstance(message, ToolMessage) and "Tool call limit exceeded" in str(message.content)]
            assert len(blocked) == (run_number + 1) * 4
            assert "Model call limits exceeded" in result["messages"][-1].content
            snapshot = await graph.aget_state(config)
            assert snapshot.values["thread_model_call_count"] == (run_number + 1) * 8
            assert snapshot.values["thread_tool_call_count"]["task"] == (run_number + 1) * 4


@pytest.mark.asyncio
async def test_main_agent_parallel_delegation_limit_allows_other_tools(tmp_path, monkeypatch):
    from deepagents import CompiledSubAgent
    from langchain_core.runnables import RunnableLambda
    from app.agent import factory
    from app.memory.checkpointer import open_checkpointer
    from app.memory.state import WorkingMemoryContext

    delegated = []

    def child(state):
        delegated.append(state["messages"][-1].content)
        return {"messages": [AIMessage(content="子任务完成")]}

    monkeypatch.setattr(factory, "network_search_agent", CompiledSubAgent(
        name="budget-child", description="本地预算验收子任务", runnable=RunnableLambda(child),
    ))
    calls = [{
        "name": "task", "args": {"subagent_type": "budget-child", "description": f"任务{index}"},
        "id": f"parallel-task-{index}", "type": "tool_call",
    } for index in range(6)]
    calls.append({"name": "update_working_memory", "args": {"updates": {"summary": "完成预算验收"}},
                  "id": "memory-update", "type": "tool_call"})
    model = RecordingModel(responses=[AIMessage(content="", tool_calls=calls), AIMessage(content="完成本轮处理")])
    monkeypatch.setattr(factory, "model", model)
    context = WorkingMemoryContext(user_id="u1", project_id="p1", thread_id="parallel-main", initial_goal="并行预算验收")
    async with open_checkpointer(tmp_path / "parallel.sqlite") as saver:
        graph = factory.create_main_agent(saver)
        result = await graph.ainvoke({"messages": [HumanMessage(content="并行委派并更新工作记忆")]},
                                    {"configurable": {"thread_id": context.thread_id}}, context=context)
    assert set(delegated) == {"任务0", "任务1", "任务2", "任务3"}
    feedback = {message.tool_call_id: message for message in result["messages"] if isinstance(message, ToolMessage)}
    assert set(feedback) == {call["id"] for call in calls}
    assert all(feedback[f"parallel-task-{index}"].status == "error" for index in (4, 5))
    assert feedback["memory-update"].status == "success"
    assert result["working_memory"]["summary"] == "完成预算验收"
    assert len(model.seen) == 2
    assert result["messages"][-1].content == "完成本轮处理"


@pytest.mark.asyncio
async def test_main_and_network_budgets_remain_independent_when_delegating(tmp_path, monkeypatch):
    from app.agent import factory
    from app.agent.subagents import network_search_agent as network
    from app.memory.checkpointer import open_checkpointer
    from app.memory.state import WorkingMemoryContext

    root_model = RecordingModel(responses=[AIMessage(content="", tool_calls=[{
        "name": "task", "args": {"subagent_type": network.network_search_agent["name"], "description": f"搜索任务{index}"},
        "id": f"root-task-{index}", "type": "tool_call",
    }]) for index in range(8)])
    child_model = RecordingModel(responses=[AIMessage(content="", tool_calls=[{
        "name": "internet_search", "args": {"query": f"子任务搜索{index}"},
        "id": f"child-search-{index}", "type": "tool_call",
    }]) for index in range(5)])
    requests = []

    def search(**kwargs):
        requests.append(kwargs)
        raise TavilyTimeoutError(1)

    monkeypatch.setattr(factory, "model", root_model)
    monkeypatch.setattr(type(network.model), "bind_tools", lambda *args, **kwargs: child_model)
    monkeypatch.setattr(tavily_tool.tavily_client, "search", search)
    monkeypatch.setattr(network.search_retry_middleware, "initial_delay", 0)
    monkeypatch.setattr(tavily_tool.monitor, "report_tool", lambda *args, **kwargs: None)
    context = WorkingMemoryContext(user_id="u1", project_id="p1", thread_id="nested-budget", initial_goal="验收主子预算隔离")
    config = {"configurable": {"thread_id": context.thread_id}}
    async with open_checkpointer(tmp_path / "nested.sqlite") as saver:
        graph = factory.create_main_agent(saver)
        result = await graph.ainvoke({"messages": [HumanMessage(content="持续委派网络搜索")]}, config, context=context)
        snapshot = await graph.aget_state(config)
    assert len(root_model.seen) == 8
    assert len(child_model.seen) == 4 * 5
    assert len(requests) == 4 * 9
    assert snapshot.values["thread_model_call_count"] == 8
    assert snapshot.values["thread_tool_call_count"]["task"] == 4
    assert "Model call limits exceeded" in result["messages"][-1].content
