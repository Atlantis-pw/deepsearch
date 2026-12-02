"""验证工具的证据边界和错误语义，不调用付费模型或真实 Redis。"""

from contextlib import contextmanager
import json

import pytest

from app.rag.models import Chunk, RetrievedChunk
from app.tools import local_rag_tools


def sample_hit(text='这是一段证据。'):
    return RetrievedChunk(Chunk('p1', 'd1', 'demo/passage/p1', 1, 'demo', 0, text), .9, 'rerank')


def fake_runtime(monkeypatch, hits=None, error=None):
    calls = []

    class Retriever:
        def search(self, query, *, domain=None):
            calls.append((query, domain))
            if error:
                raise error
            return hits or []

    @contextmanager
    def open_fake():
        calls.append('open')
        try:
            yield Retriever()
        finally:
            calls.append('closed')

    monkeypatch.setattr(local_rag_tools, 'open_local_retriever', open_fake)
    return calls


def test_evidence_preserves_source_and_marks_truncation():
    hit = sample_hit('长' * 2100)
    rows = local_rag_tools.format_evidence([hit] * 8)
    assert len(rows) == 5
    row = rows[0]
    assert row['citation'] == '[KB:p1]' and row['source_file'] == hit.chunk.source_file
    assert row['chunk_id'] == 'p1' and row['doc_id'] == 'd1' and row['page'] == 1
    assert len(row['text']) == 2000 and row['truncated'] is True
    assert len(hit.chunk.text) == 2100


def test_tool_forwards_domain_and_closes_runtime(monkeypatch):
    calls = fake_runtime(monkeypatch, [sample_hit()])
    result = json.loads(local_rag_tools.search_knowledge.invoke({'query': '问题', 'domain': 'demo'}))
    assert result['status'] == 'ok'
    assert result['evidence'][0]['text'] == '这是一段证据。'
    assert calls == ['open', ('问题', 'demo'), 'closed']


def test_empty_is_distinct_from_service_failure(monkeypatch):
    fake_runtime(monkeypatch)
    empty = json.loads(local_rag_tools.search_knowledge.invoke({'query': '问题'}))
    assert empty['status'] == 'empty' and empty['evidence'] == []
    calls = fake_runtime(monkeypatch, error=RuntimeError('不得出现在结果中的敏感错误内容'))
    raw = local_rag_tools.search_knowledge.invoke({'query': '问题'})
    assert json.loads(raw)['status'] == 'error'
    assert '敏感错误内容' not in raw and calls[-1] == 'closed'


@pytest.mark.parametrize('args', [{'query': ' '}, {'query': '问题', 'domain': ' '}])
def test_blank_input_does_not_open_services(monkeypatch, args):
    calls = fake_runtime(monkeypatch, [sample_hit()])
    assert json.loads(local_rag_tools.search_knowledge.invoke(args))['status'] == 'invalid_input'
    assert calls == []


@pytest.mark.asyncio
async def test_async_agent_can_call_sync_tool(monkeypatch):
    calls = fake_runtime(monkeypatch, [sample_hit()])
    result = json.loads(await local_rag_tools.search_knowledge.ainvoke({'query': '问题'}))
    assert result['status'] == 'ok' and calls[-1] == 'closed'


def test_knowledge_agent_registers_local_tool():
    from app.agent.subagents.knowledge_base_agent import knowledge_base_agent
    assert [item.name for item in knowledge_base_agent['tools']] == ['search_knowledge']
    assert knowledge_base_agent['name'] == '知识库助手'
    assert 'citation' in knowledge_base_agent['system_prompt']


def test_tool_marks_degraded_when_rerank_falls_back(monkeypatch):
    fallback_hit = RetrievedChunk(
        Chunk('p2', 'd2', 'fin/passage/p2', 1, '金融行业', 0, '回退证据正文。'),
        0.016,
        'rrf_fallback',
    )
    fake_runtime(monkeypatch, [fallback_hit])
    result = json.loads(local_rag_tools.search_knowledge.invoke({'query': '货币政策'}))
    assert result['status'] == 'ok'
    assert result['degraded'] is True
    assert result['evidence'][0]['retrieval'] == 'rrf_fallback'
    assert '回退' in result['message']


def test_tool_marks_not_degraded_for_normal_rerank(monkeypatch):
    fake_runtime(monkeypatch, [sample_hit()])
    result = json.loads(local_rag_tools.search_knowledge.invoke({'query': '问题'}))
    assert result['status'] == 'ok'
    assert result['degraded'] is False
