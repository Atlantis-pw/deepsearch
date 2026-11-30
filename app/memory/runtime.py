"""管理服务共享的长期记忆 Store、数据库连接与向量化客户端。"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import os
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore
from langgraph.store.postgres import AsyncPostgresStore

from app.rag.embedder import DashScopeEmbedder


PROJECT = Path(__file__).resolve().parents[2]


@asynccontextmanager
async def open_memory_store(
    *,
    backend: Literal["postgres", "memory"] | None = None,
    database_url: str | None = None,
) -> AsyncIterator[BaseStore]:
    """默认使用 PostgreSQL；memory 仅供显式选择的本地测试或临时演示。"""
    load_dotenv(PROJECT / ".env")
    selected = backend if backend is not None else os.getenv("MEMORY_STORE_BACKEND", "postgres")
    if selected not in {"postgres", "memory"}:
        raise ValueError("MEMORY_STORE_BACKEND 只能是 postgres 或 memory")
    url = database_url if database_url is not None else os.getenv("MEMORY_DATABASE_URL")
    if selected == "postgres" and (not url or not url.strip()):
        raise ValueError("缺少 MEMORY_DATABASE_URL，无法打开长期记忆数据库")

    embedder = DashScopeEmbedder(timeout=45, max_retries=2)
    index = {"dims": embedder.dim, "embed": embedder, "fields": ["content"]}
    try:
        if selected == "memory":
            yield InMemoryStore(index=index)
        else:
            # 框架负责建表、向量索引和连接池，不在业务层实现 SQL 存取。
            async with AsyncPostgresStore.from_conn_string(
                url,
                index={**index, "distance_type": "cosine", "ann_index_config": {"kind": "hnsw"}},
                pool_config={"min_size": 1, "max_size": 5, "timeout": 10,
                             "kwargs": {"connect_timeout": 10}},
            ) as store:
                await store.setup()
                yield store
    finally:
        await embedder.aclose()
