"""按工具调用创建本地检索链路，并在调用结束后关闭连接。"""

import asyncio
from contextlib import ExitStack, contextmanager
import os
from pathlib import Path

from dotenv import load_dotenv
from redis import Redis

from app.rag.embedder import DashScopeEmbedder
from app.rag.rerank_client import DashScopeRerankClient
from app.rag.reranker import Reranker
from app.rag.retriever import HybridRetriever, RerankingRetriever
from app.rag.vector_store import RedisRagStore


PROJECT = Path(__file__).resolve().parents[2]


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

    candidate_k = int(os.getenv('RAG_CANDIDATE_K', '20'))

    rrf_top_k = int(os.getenv('RAG_RRF_TOP_K', '20'))

    top_k = int(os.getenv('RAG_TOP_K', '5'))
    
    if min(candidate_k, rrf_top_k, top_k) <= 0 or rrf_top_k < top_k:
        raise ValueError('检索数量必须大于 0，RRF 候选数不能小于最终返回数')
    if top_k > 5 or rrf_top_k > 500:
        raise ValueError('工具最多返回 5 条证据，重排最多接收 500 条候选')

    with ExitStack() as stack:
        probe = Redis.from_url(url, socket_connect_timeout=5, socket_timeout=15)
        stack.callback(probe.close)
        # 索引不存在时直接报错，不能让工具悄悄创建一个空库。
        probe.execute_command('FT.INFO', index_name)
        embedder = DashScopeEmbedder(timeout=45, max_retries=2)
        stack.callback(lambda: asyncio.run(embedder.aclose()))
        stored = {key.decode(): value.decode() for key, value in probe.hgetall(
            f'deepsearch:rag_settings:{index_name}',
        ).items()}
        if stored and (stored.get('model') != embedder.model_name
                       or stored.get('dimensions') != str(embedder.dim)
                       or stored.get('prefix') != prefix):
            raise ValueError('已有索引的向量模型、维度或前缀与配置不一致')
        rerank_client = DashScopeRerankClient()
        stack.callback(rerank_client.close)
        store = RedisRagStore(embedder, redis_url=url, index_name=index_name,
                             key_prefix=prefix, embedding_dimensions=embedder.dim)
        # LangChain 将外部客户端传给 RedisVL，后者不拥有连接；需要显式关闭。
        stack.callback(store._store.index.client.close)
        stack.callback(store._store.index.disconnect)
        hybrid = HybridRetriever(store, candidate_k=candidate_k, top_k=rrf_top_k)
        yield RerankingRetriever(hybrid, Reranker(rerank_client), top_k=top_k)
