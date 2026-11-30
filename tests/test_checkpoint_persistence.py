"""离线验收：关闭连接后仍能恢复消息和任务状态，且会话彼此隔离。

不调用模型、不连接 Redis；按项目约定，由用户要求时运行。
"""

from typing import Annotated, TypedDict

import pytest
from langchain_core.messages import AnyMessage, HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from app.memory.checkpointer import open_checkpointer


class State(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    todos: list[dict[str, str]]


def build_graph(checkpointer):
    graph = StateGraph(State)
    graph.add_node("keep_state", lambda state: {})
    graph.add_edge(START, "keep_state")
    graph.add_edge("keep_state", END)
    return graph.compile(checkpointer=checkpointer)


@pytest.mark.asyncio
async def test_reopen_keeps_state_and_threads_are_isolated(tmp_path):
    path = tmp_path / "memory" / "checkpoints.db"
    first = {"configurable": {"thread_id": "session-a"}}
    other = {"configurable": {"thread_id": "session-b"}}
    todos = [{"content": "继续分析已有证据", "status": "in_progress"}]

    async with open_checkpointer(path) as saver:
        graph = build_graph(saver)
        await graph.ainvoke(
            {"messages": [HumanMessage(content="这次任务先整理资料")], "todos": todos},
            config=first,
        )

    # 重新建立连接和图，排除只从旧图的内存中取到状态的情况。
    async with open_checkpointer(path) as saver:
        graph = build_graph(saver)
        saved = await graph.aget_state(first)
        assert saved.values["messages"][0].content == "这次任务先整理资料"
        assert saved.values["todos"] == todos
        assert (await graph.aget_state(other)).values == {}

        continued = await graph.ainvoke(
            {"messages": [HumanMessage(content="接着上次继续")]}, config=first,
        )
        assert [message.content for message in continued["messages"]] == [
            "这次任务先整理资料", "接着上次继续",
        ]
        assert continued["todos"] == todos
