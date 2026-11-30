"""Small real-Redis retrieval evaluation, retaining data and a reviewable report.

Run from the project root: .venv/bin/python scripts/validate_t2retrieval_redis.py
Embeds only 300 original passages and 10 questions; reruns skip stored passages.
"""

import asyncio
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time

from dotenv import load_dotenv
from redis import Redis

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
load_dotenv(PROJECT / '.env')

from app.rag.benchmark import load_passage_chunks
from app.rag.embedder import DashScopeEmbedder
from app.rag.metrics import recall_at_k, hit_at_k, reciprocal_rank_at_k
from app.rag.retriever import reciprocal_rank_fusion
from app.rag.vector_store import RedisRagStore

INDEX = 'deepsearch_t2retrieval_smoke_v1'
PREFIX = 'deepsearch:t2retrieval:smoke:v1:chunk'
DOMAIN = 't2retrieval_zh_small'


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]


def main():
    manifest = json.loads((PROJECT / f'docs/corpora/{DOMAIN}/manifest.json').read_text())
    for name, expected in manifest['output_sha256'].items():
        if hashlib.sha256((PROJECT / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f'Dataset checksum mismatch: {name}')
    chunks = load_passage_chunks(PROJECT / f'docs/knowledge_base/{DOMAIN}/corpus.jsonl', domain=DOMAIN)
    queries = read_rows(PROJECT / f'evals/datasets/{DOMAIN}/queries.jsonl')
    qrels = read_rows(PROJECT / f'evals/datasets/{DOMAIN}/qrels.jsonl')
    rng = random.Random(42)
    selected_queries = rng.sample(queries, 10)
    qids = {row['id'] for row in selected_queries}
    gold = {qid: {row['corpus_id'] for row in qrels if row['query_id'] == qid and row['score'] > 0} for qid in qids}
    positives = set().union(*gold.values())
    selected_ids = positives | set(rng.sample(sorted({chunk.chunk_id for chunk in chunks} - positives), 300 - len(positives)))
    selected = [chunk for chunk in chunks if chunk.chunk_id in selected_ids]
    assert len(selected) == 300 and all(gold.values())
    sample_digest = hashlib.sha256(json.dumps([asdict(chunk) for chunk in selected], ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    client = Redis.from_url(os.environ['redis_url'], socket_connect_timeout=5, socket_timeout=30)
    embedder = DashScopeEmbedder(timeout=45, max_retries=2)
    try:
        client.ping()
        indexes = {item.decode() if isinstance(item, bytes) else item for item in client.execute_command('FT._LIST')}
        # Remove only the superseded FastAPI dataset; never FLUSHDB/shared data.
        if 'deepsearch_fastapi_zh_v1' in indexes:
            client.execute_command('FT.DROPINDEX', 'deepsearch_fastapi_zh_v1')
        old_keys = list(client.scan_iter(match='deepsearch:fastapi_zh:v1:chunk:*'))
        if old_keys:
            client.delete(*old_keys)
        client.delete('deepsearch:rag_settings:deepsearch_fastapi_zh_v1')
        assert not list(client.scan_iter(match='deepsearch:fastapi_zh:*'))
        print(f'Old FastAPI cleanup verified; remaining indexes before ingest: {sorted(indexes - {"deepsearch_fastapi_zh_v1"})}', flush=True)
        settings_key = f'deepsearch:rag_settings:{INDEX}'
        settings = {'sample_sha256': sample_digest, 'model': embedder.model_name, 'dimensions': str(embedder.dim), 'prefix': PREFIX, 'revision': manifest['revision']}
        stored = {key.decode(): value.decode() for key, value in client.hgetall(settings_key).items()}
        if stored and stored != settings:
            raise ValueError('Existing index settings differ; choose a new index')
        if INDEX in indexes and not stored:
            raise ValueError('Existing index has no matching settings')
        store = RedisRagStore(embedder, index_name=INDEX, key_prefix=PREFIX, embedding_dimensions=embedder.dim)
        client.hset(settings_key, mapping=settings)
        pending = [chunk for chunk in selected if not client.exists(f'{PREFIX}:{chunk.chunk_id}')]
        print(f'Sample: 10 queries, 300 passages, {len(positives)} positive passages; pending {len(pending)}', flush=True)
        for start in range(0, len(pending), 10):
            batch = pending[start:start+10]
            assert store.add_chunks(batch) == [f'{PREFIX}:{chunk.chunk_id}' for chunk in batch]
            print(f'Embedded/stored {min(start+10, len(pending))}/{len(pending)}', flush=True)
        deadline = time.monotonic() + 20
        while int(store._store.index.info()['num_docs']) != 300:
            if time.monotonic() > deadline:
                raise RuntimeError('Index count did not reach 300')
            time.sleep(0.1)
        assert {key.decode() for key in client.scan_iter(match=f'{PREFIX}:*')} == {f'{PREFIX}:{pid}' for pid in selected_ids}
        original = {chunk.chunk_id: chunk for chunk in selected}
        for pid, chunk in original.items():
            fields = client.hgetall(f'{PREFIX}:{pid}')
            assert fields[b'text'].decode() == chunk.text
            assert len(fields[b'embedding']) == embedder.dim * 4
        evaluations = []
        for query in selected_queries:
            vector = store.vector_search(query['text'], k=20, domain=DOMAIN)
            bm25 = store.bm25_search(query['text'], k=20, domain=DOMAIN)
            routes = {'vector': vector[:5], 'bm25': bm25[:5], 'rrf': reciprocal_rank_fusion([vector, bm25], rank_const=60, top_k=5)}
            result = {'query_id': query['id'], 'query': query['text'], 'relevant_ids': sorted(gold[query['id']]), 'routes': {}}
            assert [hit.score for hit in vector] == sorted(hit.score for hit in vector)
            assert [hit.score for hit in bm25] == sorted((hit.score for hit in bm25), reverse=True)
            for name, hits in routes.items():
                ids = [hit.chunk.chunk_id for hit in hits]
                assert len(ids) == len(set(ids)) and len(ids) <= 5
                assert all(hit.chunk == original[hit.chunk.chunk_id] and math.isfinite(hit.score) for hit in hits)
                relevant = gold[query['id']]
                result['routes'][name] = {
                    'recall_at_5': recall_at_k(ids, relevant), 'hit_at_5': hit_at_k(ids, relevant),
                    'reciprocal_rank_at_5': reciprocal_rank_at_k(ids, relevant),
                    'hits': [{'corpus_id': hit.chunk.chunk_id, 'score': hit.score, 'relevant': hit.chunk.chunk_id in relevant, 'preview': hit.chunk.text[:200]} for hit in hits],
                }
            evaluations.append(result)
            print(query['text'], {name: value['hit_at_5'] for name, value in result['routes'].items()}, flush=True)
        assert store.bm25_search('测试', domain='missing_domain') == []
        assert store.vector_search('测试', domain='missing_domain') == []
        averages = {name: {metric: round(sum(row['routes'][name][metric] for row in evaluations)/len(evaluations), 6) for metric in ('recall_at_5', 'hit_at_5', 'reciprocal_rank_at_5')} for name in ('vector', 'bm25', 'rrf')}
        client.save()
        report = {
            'kind': 'small_subset_labeled_integration_evaluation', 'index': INDEX, 'key_prefix': PREFIX,
            'settings': settings, 'documents': 300, 'queries': 10, 'seed': 42,
            'positive_passages': len(positives), 'candidate_k': 20, 'top_k': 5, 'rank_const': 60,
            'sample_passage_ids': sorted(selected_ids), 'averages': averages, 'evaluations': evaluations,
            'checks': {'fastapi_removed': True, 'exact_keys': True, 'text_roundtrip_all_passages': True, 'vector_dimensions_all_passages': True, 'domain_filter': True, 'redis_saved': True},
            'limitation': '10 dev queries, all judged positives retained with random distractors. Not full benchmark performance; unjudged passages are not confirmed negatives. No reranker is included.',
        }
        output = PROJECT / 'evals/results/t2retrieval_redis_validation.json'
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        print(json.dumps(averages, ensure_ascii=False, indent=2), flush=True)
        print(f'Retained index: {INDEX}; report: {output}', flush=True)
    finally:
        asyncio.run(embedder.aclose())
        client.close()


if __name__ == '__main__':
    main()
