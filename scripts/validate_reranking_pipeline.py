"""验证真实 Redis 召回、RRF 融合与百炼重排的完整链路。

在项目根目录运行：.venv/bin/python scripts/validate_reranking_pipeline.py
使用已有的 300 条数据，不重新入库；默认验证原报告中的前 3 个问题。
"""

import argparse
import asyncio
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys
import time

from dotenv import load_dotenv
from redis import Redis

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
load_dotenv(PROJECT / '.env')

from app.rag.benchmark import load_passage_chunks
from app.rag.embedder import DashScopeEmbedder
from app.rag.rerank_client import DashScopeRerankClient
from app.rag.reranker import Reranker
from app.rag.retriever import HybridRetriever, RerankingRetriever
from app.rag.vector_store import RedisRagStore

INDEX = 'deepsearch_t2retrieval_smoke_v1'
PREFIX = 'deepsearch:t2retrieval:smoke:v1:chunk'
DOMAIN = 't2retrieval_zh_small'


class ObservedHybridRetriever(HybridRetriever):
    """只记录传给重排的候选；仍执行原来的 HybridRetriever.search。"""

    def search(self, query, *, domain=None):
        self.last_candidates = super().search(query, domain=domain)
        return self.last_candidates


class ObservedRerankClient(DashScopeRerankClient):
    """记录真实服务返回，验证用户写的映射是否对应正确的候选。"""

    def __init__(self):
        super().__init__()
        self.calls = 0

    def score(self, query, documents):
        self.calls += 1
        self.last_documents = list(documents)
        self.last_scores = super().score(query, documents)
        return self.last_scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--queries', type=int, default=3)
    args = parser.parse_args()
    previous = json.loads((PROJECT / 'evals/results/t2retrieval_redis_validation.json').read_text())
    if not 1 <= args.queries <= len(previous['evaluations']):
        parser.error('--queries 必须在已有报告的问题数量范围内')
    questions = previous['evaluations'][:args.queries]
    originals = {chunk.chunk_id: chunk for chunk in load_passage_chunks(
        PROJECT / f'docs/knowledge_base/{DOMAIN}/corpus.jsonl', domain=DOMAIN,
    )}
    client = Redis.from_url(os.environ['redis_url'], socket_connect_timeout=5, socket_timeout=15)
    embedder = DashScopeEmbedder(timeout=45, max_retries=2)
    rerank_client = ObservedRerankClient()
    try:
        # 先检查既有索引与配置，避免误建空索引或使用不同的向量模型。
        info = client.execute_command('FT.INFO', INDEX)
        # redis-py 新版本可能已经把 FT.INFO 转成字典；兼容旧版扁平列表。
        pairs = info.items() if isinstance(info, dict) else zip(info[::2], info[1::2])
        info = {key.decode() if isinstance(key, bytes) else key: value for key, value in pairs}
        if int(info['num_docs']) != 300:
            raise ValueError('既有索引不是预期的 300 条数据')
        settings = {key.decode(): value.decode() for key, value in client.hgetall(f'deepsearch:rag_settings:{INDEX}').items()}
        if settings.get('model') != embedder.model_name or settings.get('dimensions') != str(embedder.dim) or settings.get('prefix') != PREFIX:
            raise ValueError('索引向量模型、维度或前缀与当前设置不一致')
        keys_before = set(client.scan_iter(match=f'{PREFIX}:*'))
        expected_keys = {f'{PREFIX}:{pid}'.encode() for pid in previous['sample_passage_ids']}
        if keys_before != expected_keys:
            raise ValueError('索引记录与原验证报告不一致')

        store = RedisRagStore(embedder, index_name=INDEX, key_prefix=PREFIX, embedding_dimensions=embedder.dim)
        hybrid = ObservedHybridRetriever(store, candidate_k=20, top_k=20, rank_const=60)
        pipeline = RerankingRetriever(hybrid, Reranker(rerank_client), top_k=5)
        observations = []
        for question in questions:
            started = time.perf_counter()
            hits = pipeline.search(question['query'], domain=DOMAIN)
            elapsed = time.perf_counter() - started
            candidates = hybrid.last_candidates
            assert len(candidates) == 20
            assert len({hit.chunk.chunk_id for hit in candidates}) == 20
            assert all(hit.retrieval == 'rrf' for hit in candidates)
            assert rerank_client.last_documents == [hit.chunk.text for hit in candidates]
            assert len(hits) == 5 and len({hit.chunk.chunk_id for hit in hits}) == 5
            for hit, row in zip(hits, rerank_client.last_scores[:5]):
                assert hit.chunk is candidates[row.index].chunk
                assert hit.chunk == originals[hit.chunk.chunk_id]
                assert hit.score == row.score and math.isfinite(hit.score)
                assert hit.retrieval == 'rerank' and hit.chunk.domain == DOMAIN
            scores = [hit.score for hit in hits]
            assert scores == sorted(scores, reverse=True)
            relevant = set(question['relevant_ids'])
            observations.append({
                'query_id': question['query_id'], 'query': question['query'],
                'elapsed_seconds': round(elapsed, 3),
                'rrf_candidate_ids': [hit.chunk.chunk_id for hit in candidates],
                'hits': [{'chunk_id': hit.chunk.chunk_id, 'source_file': hit.chunk.source_file,
                          'score': hit.score, 'retrieval': hit.retrieval,
                          'judged_relevant': hit.chunk.chunk_id in relevant,
                          'preview': hit.chunk.text[:240]} for hit in hits],
            })
            print(f"通过：{question['query']}；RRF 20 条 → 重排 5 条；耗时 {elapsed:.2f}s", flush=True)

        # 无匹配领域应返回空结果，并且不请求重排服务。
        calls_before = rerank_client.calls
        assert pipeline.search('Redis 如何持久化？', domain='not_in_this_corpus') == []
        assert rerank_client.calls == calls_before
        assert set(client.scan_iter(match=f'{PREFIX}:*')) == keys_before
        report = {
            'kind': '真实检索与重排链路验证，不是指标优化实验',
            'created_at_utc': datetime.now(timezone.utc).isoformat(),
            'index': INDEX, 'documents': 300, 'queries': len(questions),
            'candidate_k_per_route': 20, 'rrf_top_k': 20, 'rerank_top_k': 5,
            'rerank_model': rerank_client.model_name,
            'checks': {'候选映射正确': True, '原文与元数据一致': True,
                       '分数降序': True, '领域过滤': True, '未重新入库': True},
            'observations': observations,
        }
        output = PROJECT / 'evals/results/reranking_pipeline_validation.json'
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        print(f'验证完成，报告：{output}', flush=True)
    finally:
        rerank_client.close()
        try:
            asyncio.run(embedder.aclose())
        finally:
            client.close()


if __name__ == '__main__':
    main()
