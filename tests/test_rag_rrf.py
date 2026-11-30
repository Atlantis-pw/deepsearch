from math import isclose

import pytest

from app.rag.models import Chunk, RetrievedChunk
from app.rag.retriever import reciprocal_rank_fusion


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
