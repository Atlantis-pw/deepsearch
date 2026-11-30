"""两个独立进程验证长期记忆持久化；使用真实 PostgreSQL 和 embedding，不调用 LLM。"""

import argparse
import asyncio
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
from uuid import uuid4

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from langchain.tools import ToolRuntime
from app.memory.runtime import open_memory_store
from app.memory.state import WorkingMemoryContext
from app.tools.long_term_memory_tools import remember_memory, recall_memories


async def phase(name, user):
    if not user.startswith("pg-validation-"):
        raise ValueError("验证脚本只操作自己的测试用户")
    async with open_memory_store(backend="postgres") as store:
        if name == "cleanup":
            # 仅删除本次唯一测试用户下的记录，不接触真实记忆。
            for namespace in (("users", user, "memories"),
                              ("users", user, "projects", "validation-project", "memories")):
                for item in await store.asearch(namespace, limit=100):
                    await store.adelete(item.namespace, item.key)
                assert not await store.asearch(namespace)
            return {"cleaned": True}
        context = WorkingMemoryContext(user_id=user, project_id="validation-project",
            thread_id="writer-thread" if name == "write" else "reader-thread", initial_goal="验证长期记忆持久化")
        runtime = ToolRuntime(state={}, context=context, config={}, stream_writer=lambda _: None,
                              tool_call_id="persistence-check", store=store)
        if name == "write":
            for content, kind, scope in (("代码注释使用中文。", "preference", "user"),
                                         ("当前项目使用 Redis 存储 RAG 向量。", "decision", "project")):
                result = await remember_memory.coroutine(content=content, kind=kind, scope=scope, runtime=runtime)
                assert "保存成功" in result
            return {"written": 2}
        records = []
        for scope, query, expected in (("user", "用户希望代码注释用什么语言", "代码注释使用中文。"),
                                        ("project", "RAG 向量存在哪里", "当前项目使用 Redis 存储 RAG 向量。")):
            result = await recall_memories.coroutine(query=query, scope=scope, runtime=runtime)
            values = json.loads(result)
            assert len(values) == 1 and values[0]["content"] == expected
            assert values[0]["source_thread_id"] == "writer-thread"
            records.append({"scope": scope, "memory_id": values[0]["memory_id"],
                            "source_thread_id": values[0]["source_thread_id"]})
        return {"recalled": 2, "records": records}


def run_child(name, user):
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    result = subprocess.run([sys.executable, str(Path(__file__).resolve()),
        "--phase", name, "--user", user], env=env, capture_output=True, text=True, timeout=180)
    if result.returncode:
        # 不把连接串、凭据或第三方响应直接打印到终端。
        raise RuntimeError(f"持久化验证的 {name} 子进程失败，请检查数据库与 embedding 服务")
    return json.loads(result.stdout)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=["write", "read", "cleanup"])
    parser.add_argument("--user")
    args = parser.parse_args()
    if args.phase:
        print(json.dumps(asyncio.run(phase(args.phase, args.user)), ensure_ascii=False))
        return
    user = "pg-validation-" + uuid4().hex
    try:
        written = run_child("write", user)
        read = run_child("read", user)
    finally:
        cleanup = run_child("cleanup", user)
    report = {"validated_at": datetime.now(timezone.utc).isoformat(), "backend": "postgres+pgvector",
              "independent_writer_reader_processes": True, "embedding": "DashScopeEmbedder",
              "llm_called": False, **written, **read, "test_records_cleaned": cleanup["cleaned"]}
    path = PROJECT / "evals/results/postgres_memory_validation.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(f"持久化验证通过，报告：{path}")


if __name__ == "__main__":
    main()
