from math import isclose

import pytest

from app.rag.models import Chunk, RetrievedChunk
from app.rag.retriever import HybridRetriever, RerankingRetriever, reciprocal_rank_fusion


def _hit(chunk_id, score=0.1, retrieval="vector"):
    return RetrievedChunk(
        chunk=Chunk(
            chunk_id=chunk_id, doc_id="doc", source_file="a.pdf", page=1,
            domain="general", chunk_index=0, text=chunk_id,
        ),
        score=score,
        retrieval=retrieval,
    )


def test_fusion_accumulates_ranks_and_preserves_inputs():
    rankings = [
        [_hit("A"), _hit("B"), _hit("C")],
        [_hit("B", 100, "bm25"), _hit("C", 50, "bm25"), _hit("D", 1, "bm25")],
    ]
    snapshot = [ranking.copy() for ranking in rankings]
    result = reciprocal_rank_fusion(rankings)

    assert [hit.chunk.chunk_id for hit in result] == ["B", "C", "A", "D"]
    assert isclose(result[0].score, 1 / 62 + 1 / 61)
    assert all(hit.retrieval == "rrf" for hit in result)
    assert rankings == snapshot
    assert all(hit.chunk.text == hit.chunk.chunk_id for hit in result)


def test_duplicates_count_once_per_route_with_original_ranks():
    result = reciprocal_rank_fusion([
        [_hit("A"), _hit("A"), _hit("B")],
        [_hit("A")],
    ])
    scores = {hit.chunk.chunk_id: hit.score for hit in result}
    assert isclose(scores["A"], 2 / 61)
    assert isclose(scores["B"], 1 / 63)


def test_empty_routes_ties_and_top_k():
    assert reciprocal_rank_fusion([]) == []
    assert reciprocal_rank_fusion([[], []]) == []
    result = reciprocal_rank_fusion([[], [_hit("B")], [_hit("A")]], top_k=1)
    assert [hit.chunk.chunk_id for hit in result] == ["A"]


def test_raw_scores_do_not_affect_fusion():
    first = reciprocal_rank_fusion([[_hit("A", 100000), _hit("B", -3)]])
    second = reciprocal_rank_fusion([[_hit("A", -5), _hit("B", 100000)]])
    assert first == second


@pytest.mark.parametrize("kwargs", [
    {"rank_const": 0}, {"rank_const": -1}, {"top_k": 0}, {"top_k": -1},
])
def test_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([], **kwargs)


def test_weighted_rrf_prioritizes_higher_weight_route():
    # 向量第 1 名为 V1，BM25 第 1 名为 B1；偏向向量权重时 V1 应排在 B1 之前
    rankings = [
        [_hit("V1", 0.1, "vector"), _hit("SHARED", 0.2, "vector")],
        [_hit("B1", 12.0, "bm25"), _hit("SHARED", 8.0, "bm25")],
    ]
    equal_result = reciprocal_rank_fusion(rankings, weights=[1.0, 1.0])
    default_result = reciprocal_rank_fusion(rankings)
    assert equal_result == default_result

    weighted = reciprocal_rank_fusion(rankings, weights=[0.7, 0.3], top_k=3)
    assert [hit.chunk.chunk_id for hit in weighted] == ["SHARED", "V1", "B1"]
    assert isclose(weighted[1].score, 0.7 / 61)
    assert isclose(weighted[2].score, 0.3 / 61)


@pytest.mark.parametrize("bad_weights", [
    [0.7],
    [0.7, 0.2, 0.1],
    [0.0, 1.0],
    [-0.5, 1.0],
    [float("nan"), 1.0],
    [float("inf"), 1.0],
    [True, 1.0],
])
def test_invalid_weights_raise(bad_weights):
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([[_hit("A")], [_hit("B")]], weights=bad_weights)


def test_reranking_retriever_falls_back_to_rrf_on_timeout():
    """模拟重排服务超时（RuntimeError）时，应回退到 RRF Top-K 并标记 rrf_fallback。"""

    class FakeStore:
        def vector_search(self, query, *, k=20, domain=None):
            return [_hit("V1", 0.1, "vector"), _hit("V2", 0.2, "vector"), _hit("V3", 0.3, "vector")]

        def bm25_search(self, query, *, k=20, domain=None):
            return [_hit("V2", 10.0, "bm25"), _hit("B1", 9.0, "bm25")]

    class TimeoutReranker:
        def __init__(self):
            self.calls = 0

        def rerank(self, query, candidates, *, top_k=5):
            self.calls += 1
            raise RuntimeError("Rerank 网络请求失败，请检查网络或服务地址")

    hybrid = HybridRetriever(FakeStore(), candidate_k=5, top_k=5, weights=[0.7, 0.3])
    reranker = TimeoutReranker()
    pipeline = RerankingRetriever(hybrid, reranker, top_k=2, fallback_on_error=True)

    hits = pipeline.search("货币政策")
    assert reranker.calls == 1
    assert len(hits) == 2
    assert [hit.chunk.chunk_id for hit in hits] == ["V2", "V1"]
    assert all(hit.retrieval == "rrf_fallback" for hit in hits)
    assert isclose(hits[0].score, 0.7 / 62 + 0.3 / 61)
    assert isclose(hits[1].score, 0.7 / 61)

    # 关闭降级开关时，异常应原样抛出
    strict_pipeline = RerankingRetriever(hybrid, reranker, top_k=2, fallback_on_error=False)
    with pytest.raises(RuntimeError):
        strict_pipeline.search("货币政策")


def test_reranking_retriever_skips_rerank_when_hybrid_empty():
    class EmptyHybrid:
        def search(self, query, *, domain=None):
            return []

    class BoomReranker:
        def rerank(self, query, candidates, *, top_k=5):
            raise AssertionError("候选为空时不应调用重排服务")

    pipeline = RerankingRetriever(EmptyHybrid(), BoomReranker(), top_k=5)
    assert pipeline.search("没有命中的问题") == []
