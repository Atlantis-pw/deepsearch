"""按工具调用创建本地检索链路，并在调用结束后关闭连接。"""

import asyncio
from contextlib import ExitStack, contextmanager
import os
from pathlib import Path

from dotenv import load_dotenv
from redis import Redis

from app.rag.embedder import DashScopeEmbedder, SiliconFlowEmbedder
from app.rag.rerank_client import DashScopeRerankClient, SiliconFlowRerankClient
from app.rag.reranker import Reranker
from app.rag.retriever import HybridRetriever, RerankingRetriever
from app.rag.vector_store import RedisRagStore


PROJECT = Path(__file__).resolve().parents[2]


def _parse_rrf_weights(raw: str | None) -> list[float] | None:
    """解析环境变量 RAG_RRF_WEIGHTS（如 '0.7,0.3'），未设置时返回 None。"""
    if raw is None or not raw.strip():
        return None
    parts = [item.strip() for item in raw.split(",")]
    if len(parts) != 2:
        raise ValueError("RAG_RRF_WEIGHTS 必须是两个逗号分隔的正数，例如 '0.7,0.3'")
    return [float(parts[0]), float(parts[1])]


@contextmanager
def open_rag_clients(provider: str, *, max_retries: int = 2):
    """为本次检索或评测创建客户端，结束后关闭连接。"""
    if provider not in ("dashscope", "siliconflow"):
        raise ValueError("RAG_PROVIDER 必须为 dashscope 或 siliconflow")
    with ExitStack() as stack:
        key = os.getenv("SILICONFLOW_API_KEY") if provider == "siliconflow" else None
        if provider == "siliconflow" and not key:
            raise ValueError("缺少 SILICONFLOW_API_KEY")
        if key:
            embedder = SiliconFlowEmbedder(api_key=key, max_retries=max_retries)
        else:
            embedder = DashScopeEmbedder(timeout=45, max_retries=max_retries)
        stack.callback(lambda: asyncio.run(embedder.aclose()))
        rerank_client = SiliconFlowRerankClient(api_key=key) if key else DashScopeRerankClient()
        stack.callback(rerank_client.close)
        yield embedder, rerank_client


@contextmanager
def open_local_retriever():
    """供同步工具使用；异步 Agent 会在线程池内执行该工具。

    不在模块导入时连接服务，不自动创建知识库，也不重新入库。
    每次调用独立管理客户端，避免多个请求共享 requests.Session。
    """
    load_dotenv(PROJECT / '.env')
    url = os.getenv('redis_url')
    if not url:
        raise ValueError('缺少 redis_url')
    
    index_name = os.getenv('RAG_INDEX_NAME') or 'deepsearch_chunks'

    prefix = os.getenv('RAG_KEY_PREFIX') or 'deepsearch:chunk'
    provider = os.getenv('RAG_PROVIDER') or 'dashscope'

    candidate_k = int(os.getenv('RAG_CANDIDATE_K', '20'))

    rrf_top_k = int(os.getenv('RAG_RRF_TOP_K', '20'))

    top_k = int(os.getenv('RAG_TOP_K', '5'))

    rrf_weights = _parse_rrf_weights(os.getenv('RAG_RRF_WEIGHTS'))
    
    if min(candidate_k, rrf_top_k, top_k) <= 0 or rrf_top_k < top_k:
        raise ValueError('检索数量必须大于 0，RRF 候选数不能小于最终返回数')
    if top_k > 5 or rrf_top_k > 500:
        raise ValueError('工具最多返回 5 条证据，重排最多接收 500 条候选')

    with ExitStack() as stack:
        probe = Redis.from_url(url, socket_connect_timeout=5, socket_timeout=15)
        stack.callback(probe.close)
        # 索引不存在时直接报错，不能让工具悄悄创建一个空库。
        probe.execute_command('FT.INFO', index_name)
        embedder, rerank_client = stack.enter_context(open_rag_clients(provider))
        stored = {key.decode(): value.decode() for key, value in probe.hgetall(
            f'deepsearch:rag_settings:{index_name}',
        ).items()}
        if provider == 'siliconflow' and not stored:
            raise ValueError('硅基流动索引缺少向量模型配置，请先用对应模型入库')
        if stored and (stored.get('model') != embedder.model_name
                       or stored.get('dimensions') != str(embedder.dim)
                       or stored.get('prefix') != prefix):
            raise ValueError('已有索引的向量模型、维度或前缀与配置不一致')
        store = RedisRagStore(embedder, redis_url=url, index_name=index_name,
                             key_prefix=prefix, embedding_dimensions=embedder.dim)
        # LangChain 将外部客户端传给 RedisVL，后者不拥有连接；需要显式关闭。
        stack.callback(store._store.index.client.close)
        stack.callback(store._store.index.disconnect)
        hybrid = HybridRetriever(store, candidate_k=candidate_k, top_k=rrf_top_k, weights=rrf_weights)
        yield RerankingRetriever(hybrid, Reranker(rerank_client), top_k=top_k)
