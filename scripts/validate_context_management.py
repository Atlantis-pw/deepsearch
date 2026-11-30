"""使用真实模型验证上下文压缩、检查点恢复和归档回读，自动清理测试数据。"""

import argparse
import asyncio
from contextlib import ExitStack
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
from unittest.mock import patch
from uuid import uuid4


PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from langchain.agents.middleware import AgentMiddleware
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from app.agent import factory
from app.agent.context_management import ContextSummary, extract_model_usage
from app.api.context import reset_session_context, set_session_context, set_thread_context
from app.api.monitor import monitor
from app.memory.checkpointer import open_checkpointer
from app.memory.state import WorkingMemoryContext
from app.memory.middleware import WORKING_MEMORY_MESSAGE_SOURCES


GOAL = "为面试演示完善通用 RAG 和记忆系统，保留原始任务目标。"
RECALL = (
    "请根据当前会话记录和工作记忆，仅输出一个 JSON 对象。字段为 original_goal（原文引用）、"
    "vector_store、deployment、comment_language、next_step。字段值从历史中取得，"
    "采用最新明确决定。next_step 只记录待办。"
)


class ValidationToolGuard(AgentMiddleware):
    """把本次验收的工具执行限制在会话内的读取和状态更新。"""

    def wrap_tool_call(self, request, handler):
        name = request.tool_call["name"]
        allowed = name in {"read_file_content", "update_working_memory", "write_todos", "read_file"}
        progress_write = name in {"write_file", "edit_file"} and request.tool_call["args"].get("file_path") == "/progress.md"
        assert allowed or progress_write, "模型提出了验收范围外的工具操作"
        return handler(request)

    async def awrap_tool_call(self, request, handler):
        name = request.tool_call["name"]
        allowed = name in {"read_file_content", "update_working_memory", "write_todos", "read_file"}
        progress_write = name in {"write_file", "edit_file"} and request.tool_call["args"].get("file_path") == "/progress.md"
        assert allowed or progress_write, "模型提出了验收范围外的工具操作"
        return await handler(request)


class ValidationTrace(BaseCallbackHandler):
    """仅在内存中保留请求以校验原文，报告只写入用量和验收结果。"""

    run_inline = True

    def __init__(self):
        self.phase = ""
        self.requests = {}
        self.calls = []

    def on_chat_model_start(self, serialized, messages, *, run_id, **kwargs):
        history = deepcopy(messages[0])
        first = history[0].content if history else ""
        kind = "summary" if isinstance(first, str) and first.startswith("你负责为持续进行的任务生成结构化对话摘要") else "agent"
        self.requests[run_id] = {
            "phase": self.phase, "kind": kind, "messages": history,
            "tools": deepcopy(kwargs.get("invocation_params", {}).get("tools")),
        }

    def on_llm_end(self, response, *, run_id, **kwargs):
        request = self.requests[run_id]
        message = response.generations[0][0].message
        self.calls.append({
            "phase": request["phase"], "kind": request["kind"],
            "usage": extract_model_usage(message),
        })


def seed_history(code):
    facts = [
        GOAL,
        "已经决定 vector_store=Redis，因为可以复用现有服务。",
        "最初的演示部署决定为 deployment=container。",
        "用户约定 comment_language=zh-CN，重要业务逻辑由用户手写；next_step=MEMORY_INTEGRATION。",
        "已完成分块、嵌入和检索串联。",
        "联调记录六，没有新增决策。",
        "联调记录七，没有新增决策。",
        "联调记录八，没有新增决策。",
    ]
    messages = []
    for index, fact in enumerate(facts):
        messages.append(HumanMessage(id=f"seed-user-{index}", content=fact))
        if index < 2:
            content = json.dumps({
                "verification_code": code if index == 0 else "SECOND-FIXTURE",
                "sample": ("a" if index == 0 else "b") * 44000,
            })
            call_id = f"seed-call-{index}"
            messages.extend([
                AIMessage(id=f"seed-call-message-{index}", content="", tool_calls=[{
                    "name": "read_file_content", "args": {"filename": f"fixture-{index}.json"},
                    "id": call_id, "type": "tool_call",
                }]),
                ToolMessage(id=f"seed-tool-{index}", name="read_file_content", tool_call_id=call_id, content=content),
            ])
        messages.append(AIMessage(id=f"seed-answer-{index}", content="已记录这条联调信息。"))
    messages.append(HumanMessage(content=RECALL))
    return messages


def final_json(state):
    message = next(message for message in reversed(state["messages"]) if isinstance(message, AIMessage) and not message.tool_calls)
    text = message.content.strip()
    if text.startswith("```"):
        text = "\n".join(text.splitlines()[1:-1]).strip()
    result = json.loads(text)
    assert isinstance(result, dict), "主模型需要返回 JSON 对象"
    return result


def verify_answer(answer, deployment):
    expected = {
        "original_goal": GOAL, "vector_store": "Redis", "deployment": deployment,
        "comment_language": "zh-CN", "next_step": "MEMORY_INTEGRATION",
    }
    assert answer == expected, f"历史信息恢复不一致，实际结果为 {json.dumps(answer, ensure_ascii=False)}"


async def invoke(saver, main_model, summary_model, context, messages, trace):
    original_create = factory.create_deep_agent

    def guarded_create(**kwargs):
        kwargs["middleware"] = [*kwargs["middleware"], ValidationToolGuard()]
        return original_create(**kwargs)

    with ExitStack() as stack:
        stack.enter_context(patch.object(factory, "model", main_model))
        stack.enter_context(patch.object(factory, "memory_judge_model", summary_model))
        stack.enter_context(patch.object(factory, "create_deep_agent", guarded_create))
        graph = factory.create_main_agent(saver)
        config = {"configurable": {"thread_id": context.thread_id}, "recursion_limit": 100, "callbacks": [trace]}
        state = await asyncio.wait_for(graph.ainvoke({"messages": messages}, config, context=context), timeout=120)
        snapshot = await graph.aget_state(config)
    assert not snapshot.interrupts, "验收中出现了待处理审批"
    return state, snapshot.values


def verify_summary(values, trace, phase):
    event = values["_summarization_event"]
    summary = ContextSummary.model_validate(event["summary_message"].additional_kwargs["context_summary"])
    assert summary.original_goal == GOAL, "摘要改写了原始目标"
    recent = values["messages"][event["cutoff_index"]:]
    assert sum(isinstance(message, HumanMessage) for message in recent) == 4, "近期原文轮数不正确"
    assert event["file_path"] in values["files"], "摘要历史未保存到检查点文件状态"
    actual = [request for request in trace.requests.values() if request["phase"] == phase and request["kind"] == "agent"][0]
    # 最后一条助手回答在调用后才追加，其余近期消息应逐条保留原文和工具调用。
    expected = [message.model_dump(exclude={"id", "response_metadata", "usage_metadata"}) for message in recent[:-1]]
    sent = [message for message in actual["messages"]
            if message.additional_kwargs.get("lc_source") not in WORKING_MEMORY_MESSAGE_SOURCES]
    assert [message.model_dump(exclude={"id", "response_metadata", "usage_metadata"}) for message in sent[-len(expected):]] == expected, "近期消息原文发生变化"
    return {"cutoff_index": event["cutoff_index"], "recent_turns": 4, "summary": summary.model_dump(mode="json")}


def verify_fixed_prefix(trace):
    """对实际发给服务商的各轮请求检查固定系统内容、任务锚点和工具顺序。"""
    systems, goals, tools = set(), set(), set()
    requests = [request for request in trace.requests.values() if request["kind"] == "agent"]
    for request in requests:
        system = next(message for message in request["messages"] if isinstance(message, SystemMessage))
        anchors = [message for message in request["messages"]
                   if message.additional_kwargs.get("lc_source") == "working_memory_goal"]
        assert len(anchors) == 1, "每次模型请求应包含一个原始任务锚点"
        assert request["tools"] is not None, "模型回调缺少实际工具定义"
        systems.add(hashlib.sha256(json.dumps(system.content, ensure_ascii=False).encode()).hexdigest())
        goals.add(hashlib.sha256(anchors[0].content.encode()).hexdigest())
        tools.add(hashlib.sha256(json.dumps(request["tools"], ensure_ascii=False).encode()).hexdigest())
    assert len(systems) == len(goals) == len(tools) == 1, "固定前缀或工具定义在请求之间发生变化"
    return {"passed": True, "agent_requests_checked": len(requests),
            "system_sha256": systems.pop(), "goal_sha256": goals.pop(), "tools_sha256": tools.pop()}


async def validate(work, report):
    code = "ARCHIVE-CHECK-" + uuid4().hex
    context = WorkingMemoryContext(user_id="context-validation", project_id="isolated-demo", thread_id=uuid4().hex, initial_goal=GOAL)
    session = work / "session"
    session.mkdir()
    tokens = set_session_context(str(session)), set_thread_context(context.thread_id)
    trace = ValidationTrace()
    monitor_events = []

    def capture(event, message, data=None):
        if event in {"context_usage", "model_usage"}:
            monitor_events.append({"phase": trace.phase, "event": event, "data": data})

    try:
        async with factory.model.root_async_client.with_options(max_retries=0, timeout=40.0) as client:
            main_model = factory.model.model_copy(update={
                "async_client": client.chat.completions, "root_async_client": client,
                "max_tokens": 700,
                "extra_body": {**(factory.model.extra_body or {}), "thinking": {"type": "disabled"}},
                "model_kwargs": {**factory.model.model_kwargs, "tool_choice": "none"},
            })
            summary_model = factory.memory_judge_model.model_copy(update={
                "async_client": client.chat.completions, "root_async_client": client,
                "max_tokens": 2200,
                "profile": {**(factory.memory_judge_model.profile or {}), "max_input_tokens": 4096},
            })
            report["test_trigger"] = {"fraction": 0.75, "test_profile_input_tokens": 4096}
            with patch.object(monitor, "_emit", capture):
                async with open_checkpointer(work / "checkpoints.sqlite") as saver:
                    trace.phase = "first_compression"
                    state, values = await invoke(saver, main_model, summary_model, context, seed_history(code), trace)
                    answer = final_json(state)
                    verify_answer(answer, "container")
                    first = verify_summary(values, trace, trace.phase)
                    cleared = [message for message in values["messages"] if isinstance(message, ToolMessage) and message.additional_kwargs.get("context_cleared")]
                    assert len(cleared) == 2, "两段较早工具结果应自动归档并清理"
                    refs = [json.loads(message.content)["archive_ref"] for message in cleared]
                    original = json.loads((session / refs[0]).read_text(encoding="utf-8"))
                    assert code in original["message"]["content"], "归档原文缺少校验码"
                    assert code not in json.dumps(first["summary"], ensure_ascii=False), "校验码应通过后续工具读取取得"
                    report["phases"].append({"name": trace.phase, "passed": True, "answer": answer, "archived_tool_results": 2, **first})
                    print("首次压缩通过，保留四轮原文，两段旧工具结果完成归档。", flush=True)

                    trace.phase = "continuous_compression"
                    additions = [
                        HumanMessage(content="纠正部署决定，当前 deployment=local_venv，替代 container。原因是先快速演示。保留其余已确认约定。"),
                        AIMessage(content="已记录最新部署决定及原因。"),
                    ]
                    for index in range(4):
                        additions.extend([HumanMessage(content=f"追加联调记录 {index}，保持已确认决策。"), AIMessage(content="已记录。")])
                    additions.append(HumanMessage(content=RECALL))
                    state, values = await invoke(saver, main_model, summary_model, context, additions, trace)
                    answer = final_json(state)
                    verify_answer(answer, "local_venv")
                    second = verify_summary(values, trace, trace.phase)
                    assert second["cutoff_index"] > first["cutoff_index"], "连续压缩未推进历史覆盖范围"
                    assert "local_venv" in json.dumps(second["summary"], ensure_ascii=False), "最新纠正未进入合并摘要"
                    report["phases"].append({"name": trace.phase, "passed": True, "answer": answer, **second})
                    print("连续压缩通过，旧摘要合并新增历史，保留最新纠正。", flush=True)

                # 关闭 SQLite 和图后重新创建，从磁盘检查点继续会话。
                async with open_checkpointer(work / "checkpoints.sqlite") as saver:
                    trace.phase = "checkpoint_reopen"
                    continuation = context.model_copy(update={"initial_goal": "本次续聊"})
                    state, values = await invoke(saver, main_model, summary_model, continuation, [HumanMessage(content=RECALL)], trace)
                    answer = final_json(state)
                    verify_answer(answer, "local_venv")
                    restored = verify_summary(values, trace, trace.phase)
                    report["phases"].append({"name": trace.phase, "passed": True, "answer": answer, **restored})
                    print("检查点重开通过，原始目标、决策和用户约定保持。", flush=True)

                    trace.phase = "archive_readback"
                    start = len(values["messages"])
                    tool_model = main_model.model_copy(update={"model_kwargs": {**factory.model.model_kwargs, "tool_choice": "auto"}})
                    question = (
                        f"本次授权读取归档。请调用 read_file_content，filename={refs[0]}。"
                        "解析返回 JSON 中 message.content 的原始工具结果，找到 verification_code，"
                        "最终只输出该校验码。"
                    )
                    state, values = await invoke(saver, tool_model, summary_model, continuation, [HumanMessage(content=question)], trace)
                    new_messages = state["messages"][start:]
                    calls = [call for message in new_messages if isinstance(message, AIMessage) for call in message.tool_calls
                             if call["name"] == "read_file_content" and call["args"].get("filename") == refs[0]]
                    assert calls, "主 Agent 未实际调用归档读取工具"
                    results = [message for message in new_messages if isinstance(message, ToolMessage) and message.tool_call_id in {call["id"] for call in calls}]
                    assert results and code in results[-1].content, "归档读取工具未返回完整校验码"
                    final = next(message.content for message in reversed(new_messages) if isinstance(message, AIMessage) and not message.tool_calls)
                    assert code in final, "主模型未正确读取归档校验码"
                    returned = json.loads(results[-1].content)["message"]["content"]
                    assert returned == original["message"]["content"], "回读原文与保存原文不一致"
                    report["phases"].append({
                        "name": trace.phase, "passed": True, "actual_tool_call": "read_file_content",
                        "content_sha256": hashlib.sha256(returned.encode()).hexdigest(),
                    })
                    print("归档回读通过，真实工具调用返回原文，模型正确读出校验码。", flush=True)
        report["fixed_prefix"] = verify_fixed_prefix(trace)
        report["model_calls"] = trace.calls
        report["monitor_events"] = monitor_events
        assert all(any(call["kind"] == "summary" and call["phase"] == phase for call in trace.calls)
                   for phase in ["first_compression", "continuous_compression", "checkpoint_reopen"]), "验收阶段缺少真实摘要调用"
    finally:
        report["model_calls"] = trace.calls
        report["monitor_events"] = monitor_events
        reset_session_context(*tokens)


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-root", type=Path, default=PROJECT / "work")
    parser.add_argument("--report", type=Path, default=PROJECT / "app/data/validation/context_management.json")
    args = parser.parse_args()
    args.work_root.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="context-validation-", dir=args.work_root))
    report = {"validated_at": datetime.now(timezone.utc).isoformat(), "passed": False,
              "real_llm": True, "synthetic_history": True, "phases": []}
    try:
        await validate(work, report)
        report["passed"] = True
    except Exception as exc:
        report["failure"] = {"type": type(exc).__name__, "http_status": getattr(exc, "status_code", None)}
        if isinstance(exc, AssertionError):
            report["failure"]["reason"] = str(exc)
        print("验收失败，" + json.dumps(report["failure"], ensure_ascii=False), flush=True)
    finally:
        if report["passed"]:
            shutil.rmtree(work)
        else:
            # 失败时保留检查点和归档，便于按报告路径继续排查。
            report["recovery_directory"] = str(work)
        report["temporary_artifacts_cleaned"] = not work.exists()
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"验收报告已保存到 {args.report}", flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
