"""用两个独立进程验证会话与工作状态持久化，不调用模型或 Redis。

运行：.venv/bin/python scripts/validate_memory_checkpoint.py
测试数据库放入独立 work 子目录，成功或失败后均由临时目录管理器清理。
正式报告保存在 evals/results/memory_checkpoint_validation.json。
"""

import argparse
import asyncio
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Annotated, TypedDict
from uuid import uuid4

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from langchain_core.messages import AnyMessage, HumanMessage
from langgraph.graph import START, END, StateGraph
from langgraph.graph.message import add_messages

from app.memory.checkpointer import open_checkpointer


class DemoState(TypedDict):
    """仅用于验证持久化，不是正式工作记忆模型。"""

    messages: Annotated[list[AnyMessage], add_messages]
    todos: list[dict[str, str]]


async def worker(phase, path, marker):
    config = {'configurable': {'thread_id': 'memory-demo-a'}}
    other = {'configurable': {'thread_id': 'memory-demo-b'}}
    todos = [{'content': '完成记忆系统设计', 'status': 'in_progress'}]
    async with open_checkpointer(path) as saver:
        builder = StateGraph(DemoState)
        builder.add_node('keep_state', lambda state: {})
        builder.add_edge(START, 'keep_state')
        builder.add_edge('keep_state', END)
        graph = builder.compile(checkpointer=saver)
        if phase == 'write':
            await graph.ainvoke({'messages': [HumanMessage(content=marker)], 'todos': todos}, config)
        else:
            restored = await graph.aget_state(config)
            assert restored.values['messages'][0].content == marker
            assert restored.values['todos'] == todos
            assert (await graph.aget_state(other)).values == {}
            continued = await graph.ainvoke({'messages': [HumanMessage(content='继续之前的任务')]}, config)
            assert len(continued['messages']) == 2 and continued['todos'] == todos
    # 退出 async with 后才打印，确保成功结果包含数据库连接已经关闭这一条件。
    print(json.dumps({'phase': phase, 'pid': os.getpid(), 'connection_closed': True}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=['write', 'read'])
    parser.add_argument('--db', type=Path)
    parser.add_argument('--marker')
    parser.add_argument('--work-dir', type=Path, default=PROJECT / 'work')
    args = parser.parse_args()
    if args.phase:
        if args.db is None or args.marker is None:
            parser.error('子进程需要 --db 和 --marker')
        asyncio.run(worker(args.phase, args.db, args.marker))
        return
    work_root = args.work_dir.resolve()
    root_created = not work_root.exists()
    work_root.mkdir(parents=True, exist_ok=True)
    phases = []
    try:
        with tempfile.TemporaryDirectory(prefix='checkpoint-verify-', dir=work_root) as temp:
            db = Path(temp) / 'checkpoints.sqlite'
            marker = '任务验证-' + uuid4().hex
            for phase in ('write', 'read'):
                result = subprocess.run(
                    [sys.executable, str(Path(__file__).resolve()), '--phase', phase,
                     '--db', str(db), '--marker', marker],
                    capture_output=True, text=True, check=True, timeout=30,
                    env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'},
                )
                phases.append(json.loads(result.stdout))
            assert phases[0]['pid'] != phases[1]['pid']
            assert db.exists()
        report = {
            'created_at_utc': datetime.now(timezone.utc).isoformat(),
            'scope': '两个独立进程，真实 LangGraph + AsyncSqliteSaver；无聊天模型、HTTP 或工具副作用测试',
            'phases': phases,
            'checks': {'进程不同': True, '消息恢复': True, '待办恢复': True,
                       '会话隔离': True, '继续追加消息': True, '临时数据库已清理': True},
        }
        output = PROJECT / 'evals/results/memory_checkpoint_validation.json'
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        print(f'验证通过：两个进程恢复消息和待办、隔离会话、继续追加；报告：{output}')
    finally:
        if root_created:
            # 只移除本次创建且为空的父目录；不递归删除其他任务文件。
            try:
                work_root.rmdir()
            except OSError:
                pass


if __name__ == '__main__':
    main()
