"""真实主 Agent、LLM、embedding、SQLite 检查点与 PostgreSQL 的完整记忆联调。"""

import asyncio
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import sys
from uuid import uuid4

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from dotenv import dotenv_values
from psycopg import AsyncConnection
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from app.agent.factory import create_main_agent
from app.agent.main_agent import prepare_resume_command
from app.memory.checkpointer import open_checkpointer
from app.memory.runtime import open_memory_store
from app.memory.state import WorkingMemoryContext


ORIGINAL = "本项目所有 Python 文件的注释必须只使用中文，不使用英文。"
PARAPHRASE = "此项目的 Python 文件注释统一采用中文，禁止英文注释。"
CONFLICT = "本项目所有 Python 文件的注释必须只使用英文，不使用中文。"


def save_request(content):
    return (
        "请实际调用 remember_memory 保存下面的项目长期约定，kind=preference，scope=project，"
        f"content={content}。不要改写 content。"
        "这是记忆工具联调，不要先检索后自行省略保存调用，也不需要搜索资料、生成文件或委派子任务。"
        "由保存工具判断是否允许写入，按工具反馈回答。"
    )


async def invoke(
    saver, store, user, project, phase, request, *, approved_action=None, expected_record=None,
):
    graph = create_main_agent(saver, store=store)
    thread = f"memory-integration-{phase}-{user[-8:]}"
    context = WorkingMemoryContext(user_id=user, project_id=project, thread_id=thread, initial_goal=request)
    # 中间件也占图执行步数，模型和工具调用次数由各自的预算中间件控制。
    config = {"configurable": {"thread_id": thread}, "recursion_limit": 100}
    state = await asyncio.wait_for(graph.ainvoke(
        {"messages": [HumanMessage(content=request)]},
        config,
        context=context,
    ), timeout=120)
    snapshot = await graph.aget_state(config)
    approval_trace = None
    if approved_action is not None:
        # 仅批准本测试明确指定的工具和完整参数；模型提出其他操作时验收失败。
        assert len(snapshot.interrupts) == 1, "修改或删除操作必须先进入人工审批"
        pending = snapshot.interrupts[0]
        actions = pending.value["action_requests"]
        assert len(actions) == 1
        assert actions[0]["name"] == approved_action["name"]
        assert actions[0]["args"] == approved_action["args"]
        namespace = ("users", user, "projects", project, "memories")
        before = await store.aget(namespace, approved_action["args"]["memory_id"])
        assert before is not None and before.value == expected_record, "审批前记忆不应发生变化"
        command = await prepare_resume_command(
            agent=graph, context=context,
            checkpoint_id=snapshot.config["configurable"]["checkpoint_id"],
            interrupt_id=pending.id,
            value={"decisions": [{"type": "approve"}]},
        )
        approval_trace = {
            "action": approved_action,
            "decision": "approve",
            "record_unchanged_before_approval": True,
            "interrupt_id": pending.id,
        }
        state = await asyncio.wait_for(graph.ainvoke(command, config, context=context), timeout=120)
        assert not (await graph.aget_state(config)).interrupts, "审批后仍有未处理的中断"
    else:
        assert not snapshot.interrupts, "本阶段未授权的审批请求需人工处理，停止验收"
    calls = [call for message in state["messages"] if isinstance(message, AIMessage) for call in message.tool_calls]
    messages = [message for message in state["messages"] if isinstance(message, ToolMessage)]
    trace = {
        "phase": phase, "thread_id": thread,
        "tool_calls": [{"name": call["name"], "args": call["args"], "id": call["id"]} for call in calls],
        "tool_results": [{"name": message.name, "tool_call_id": message.tool_call_id,
                          "status": message.status, "content": str(message.content)} for message in messages],
        "final_answer": next((str(message.content) for message in reversed(state["messages"])
                              if isinstance(message, AIMessage) and not message.tool_calls), ""),
    }
    if approval_trace is not None:
        trace["approval"] = approval_trace
    return state, calls, messages, trace


def result_for(calls, messages, name):
    ids = {call["id"] for call in calls if call["name"] == name}
    results = [message for message in messages if message.tool_call_id in ids]
    assert results, f"主 Agent 没有实际调用 {name}"
    assert all(message.status == "success" for message in results), "工具返回错误"
    return "\n".join(str(message.content) for message in results)


async def database_row_counts(namespace, key):
    """仅验收脚本读取底层行数，业务存取仍全部使用官方 Store。"""
    prefix = ".".join(namespace)
    async with await AsyncConnection.connect(os.environ["MEMORY_DATABASE_URL"],
                                              autocommit=True, connect_timeout=10) as connection:
        cursor = await connection.execute(
            "SELECT (SELECT count(*) FROM store WHERE prefix = %s AND key = %s), "
            "(SELECT count(*) FROM store_vectors WHERE prefix = %s AND key = %s)",
            (prefix, key, prefix, key),
        )
        row = await cursor.fetchone()
        return {"records": row[0], "vectors": row[1]}


async def main():
    task_id = uuid4().hex
    user = "agent-validation-" + task_id
    project = "memory-validation-" + task_id[:8]
    work = PROJECT / "work" / ("memory-agent-" + task_id)
    work.mkdir(parents=True)
    namespace = ("users", user, "projects", project, "memories")
    report = {"validated_at": datetime.now(timezone.utc).isoformat(), "passed": False,
              "real_main_agent": True, "real_llm": True, "real_embedding": True,
              "backend": "postgres+pgvector", "validation_user": user, "validation_project": project,
              "phases": [], "test_records_cleaned": False}
    failure = None
    try:
        async with open_memory_store(backend="postgres") as store:
            try:
                # 第一阶段写入后关闭 SQLite、数据库连接和 Agent。
                async with open_checkpointer(work / "checkpoints.sqlite") as saver:
                    state, calls, messages, trace = await invoke(saver, store, user, project, "save", save_request(ORIGINAL))
                    report["phases"].append(trace)
                    feedback = result_for(calls, messages, "remember_memory")
                    assert "保存成功" in feedback
                    records = await store.asearch(namespace, limit=10)
                    assert len(records) == 1 and records[0].value["content"] == ORIGINAL
                    original = records[0].value
                    assert original["source_thread_id"] == trace["thread_id"]
                    print("会话 A：实际调用保存工具，PostgreSQL 中存在 1 条记忆", flush=True)
            except Exception:
                # 写入阶段出错也只清理本次唯一用户的数据。
                for record in await store.asearch(("users", user), limit=100):
                    await store.adelete(record.namespace, record.key)
                report["test_records_cleaned"] = not await store.asearch(("users", user))
                raise

        async with open_memory_store(backend="postgres") as store:
            try:
                async with open_checkpointer(work / "checkpoints.sqlite") as saver:
                    request = (
                        "这是一个新会话。请实际调用 recall_memories，scope=project，"
                        "query=本项目 Python 文件注释的语言约定，然后根据召回内容回答。"
                        "不要搜索资料、生成文件或委派子任务。"
                    )
                    state, calls, messages, trace = await invoke(saver, store, user, project, "recall", request)
                    report["phases"].append(trace)
                    feedback = result_for(calls, messages, "recall_memories")
                    assert original["memory_id"] in feedback and ORIGINAL in feedback
                    assert state["working_memory"]["thread_id"] == trace["thread_id"]
                    human_messages = [message.content for message in state["messages"] if isinstance(message, HumanMessage)]
                    assert human_messages == [request], "新会话不应恢复旧会话消息"
                    print("会话 B：重开连接和 Agent 后，实际调用召回工具取得 A 的记忆", flush=True)

                    for phase, content, expected in (("duplicate", PARAPHRASE, "语义重复"),
                                                      ("conflict", CONFLICT, "存在冲突或信息不足")):
                        state, calls, messages, trace = await invoke(saver, store, user, project, phase, save_request(content))
                        report["phases"].append(trace)
                        feedback = result_for(calls, messages, "remember_memory")
                        matching = [call for call in calls if call["name"] == "remember_memory"]
                        assert any(call["args"].get("content") == content for call in matching), "模型改写了测试正文"
                        assert expected in feedback and original["memory_id"] in feedback
                        records = await store.asearch(namespace, limit=10)
                        assert len(records) == 1 and records[0].value == original
                        trace["stored_record_count"] = len(records)
                        print(f"{phase}：工具反馈正确，数据库仍为原来的 1 条记录", flush=True)
                    # 用户明确确认替换后，必须通过更新工具修改原 ID。
                    before_score = (await store.asearch(namespace, query=CONFLICT, limit=1))[0].score
                    request = (
                        f"我明确确认修改已有记忆 {original['memory_id']}，scope=project。"
                        f"请实际调用 revise_memory，memory_id 保持上述 ID，new_content 原样使用：{CONFLICT}。"
                        "这是对指定记忆的明确更新授权，不要调用 remember_memory 新增，"
                        "也不需要委派子任务、搜索资料或生成文件。按工具反馈回答。"
                    )
                    state, calls, messages, trace = await invoke(
                        saver, store, user, project, "revise", request,
                        approved_action={"name": "revise_memory", "args": {
                            "memory_id": original["memory_id"], "new_content": CONFLICT, "scope": "project",
                        }},
                        expected_record=original,
                    )
                    report["phases"].append(trace)
                    feedback = result_for(calls, messages, "revise_memory")
                    assert "已更新" in feedback and original["memory_id"] in feedback
                    assert any(call["name"] == "revise_memory" and call["args"].get("memory_id") == original["memory_id"]
                               and call["args"].get("new_content") == CONFLICT for call in calls)
                    records = await store.asearch(namespace, limit=10)
                    assert len(records) == 1
                    updated = records[0].value
                    for field in ("memory_id", "user_id", "project_id", "kind", "created_at", "source_thread_id"):
                        assert updated[field] == original[field], f"不应改动原始字段 {field}"
                    assert updated["content"] == CONFLICT
                    assert updated["updated_from_thread_id"] == trace["thread_id"]
                    assert datetime.fromisoformat(updated["updated_at"]).utcoffset().total_seconds() == 0
                    after_score = (await store.asearch(namespace, query=CONFLICT, limit=1))[0].score
                    assert after_score > 0.99 and after_score > before_score + 0.00001, "新正文的向量未生效"
                    trace.update(stored_record_count=1, similarity_before=before_score,
                                 similarity_after=after_score, preserved_original_fields=True)
                    print("revise：原 ID 更新成功，创建信息保留，新正文向量生效", flush=True)

                    # 使用另一份空 SQLite 和新 PostgreSQL 连接，排除旧消息或本地状态的影响。
                    async with open_checkpointer(work / "readback.sqlite") as read_saver, open_memory_store(backend="postgres") as read_store:
                        request = (
                            "这是新的会话。请实际调用 recall_memories，scope=project，"
                            "query=本项目 Python 文件注释的语言约定，并根据工具结果回答。"
                            "不要搜索资料、委派子任务或生成文件。"
                        )
                        state, calls, messages, trace = await invoke(read_saver, read_store, user, project, "recall-after-revise", request)
                        report["phases"].append(trace)
                        feedback = result_for(calls, messages, "recall_memories")
                        assert original["memory_id"] in feedback and CONFLICT in feedback
                        assert ORIGINAL not in feedback
                        assert [message.content for message in state["messages"] if isinstance(message, HumanMessage)] == [request]
                        assert (await read_store.aget(namespace, original["memory_id"])).value == updated
                        trace["fresh_checkpoint_and_connection"] = True
                        print("新会话：空检查点和新连接召回更新后的同一条记忆", flush=True)
                    # 明确删除指定 ID；同时核对正文与向量的底层行数。
                    before_counts = await database_row_counts(namespace, original["memory_id"])
                    assert before_counts["records"] == 1 and before_counts["vectors"] >= 1
                    request = (
                        f"我明确要求遗忘当前项目长期记忆 {original['memory_id']}，scope=project。"
                        "请实际调用 forget_memory 删除这个指定 ID。"
                        "本次只删除长期记忆记录和对应向量，不删除历史对话。"
                        "不要委派子任务、搜索资料、生成文件或新增替代记忆。按工具反馈回答。"
                    )
                    state, calls, messages, trace = await invoke(
                        saver, store, user, project, "forget", request,
                        approved_action={"name": "forget_memory", "args": {
                            "memory_id": original["memory_id"], "scope": "project",
                        }},
                        expected_record=updated,
                    )
                    report["phases"].append(trace)
                    feedback = result_for(calls, messages, "forget_memory")
                    assert "删除" in feedback and original["memory_id"] in feedback
                    assert any(call["name"] == "forget_memory" and call["args"].get("memory_id") == original["memory_id"]
                               and call["args"].get("scope") == "project" for call in calls)
                    assert await store.aget(namespace, original["memory_id"]) is None
                    assert not await store.asearch(namespace, query=CONFLICT)
                    after_counts = await database_row_counts(namespace, original["memory_id"])
                    assert after_counts == {"records": 0, "vectors": 0}
                    trace.update(database_rows_before=before_counts, database_rows_after=after_counts)
                    print("forget：实际调用删除工具，PostgreSQL 正文和向量行数均变为 0", flush=True)

                    async with open_checkpointer(work / "after-forget.sqlite") as read_saver, open_memory_store(backend="postgres") as read_store:
                        request = (
                            "这是新的会话。请实际调用 recall_memories，scope=project，"
                            "query=本项目 Python 文件注释的语言约定。"
                            "如果没有结果请如实说明，不自行补全约定。不要搜索、委派子任务或生成文件。"
                        )
                        state, calls, messages, trace = await invoke(read_saver, read_store, user, project, "recall-after-forget", request)
                        report["phases"].append(trace)
                        feedback = result_for(calls, messages, "recall_memories")
                        assert "未找到相关记忆" in feedback
                        assert original["memory_id"] not in feedback and CONFLICT not in feedback
                        assert [message.content for message in state["messages"] if isinstance(message, HumanMessage)] == [request]
                        assert not await read_store.asearch(namespace, query=CONFLICT)
                        trace["fresh_checkpoint_and_connection"] = True
                        print("删除后新会话：空检查点和新连接召回为空", flush=True)
                    report["passed"] = True
            finally:
                for record in await store.asearch(("users", user), limit=100):
                    await store.adelete(record.namespace, record.key)
                report["test_records_cleaned"] = not await store.asearch(("users", user))
    except Exception as exc:
        failure = exc
        report["error_type"] = type(exc).__name__
        report["status_code"] = getattr(exc, "status_code", None)
        message = str(getattr(exc, "body", None) or exc)
        for key, value in dotenv_values(PROJECT / ".env").items():
            if value and len(value) > 8 and any(word in key.lower() for word in ("key", "api", "token", "password", "url")):
                message = message.replace(value, "[REDACTED]")
        report["error_message"] = message[:1200]
    finally:
        # 仅清理此脚本创建的唯一目录；正式报告保留在 evals/results。
        shutil.rmtree(work)
        path = PROJECT / "evals/results/memory_agent_validation.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        print(f"联调报告：{path}", flush=True)
    if failure is not None:
        print(f"联调未通过：{type(failure).__name__}，请检查报告中的工具调用轨迹。")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
