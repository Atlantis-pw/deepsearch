import pytest

from app.rag.rerank_client import DashScopeRerankClient, RerankScore


def test_scores_keep_original_positions_not_returned_rank():
    body = {'output': {'results': [
        {'index': 2, 'relevance_score': .9},
        {'index': 0, 'relevance_score': .5},
        {'index': 1, 'relevance_score': .1},
    ]}}
    assert DashScopeRerankClient._parse_scores(body, 3) == [
        RerankScore(2, .9), RerankScore(0, .5), RerankScore(1, .1),
    ]


@pytest.mark.parametrize('rows', [
    [{'index': 0, 'relevance_score': .9}],
    [{'index': 0, 'relevance_score': .9}, {'index': 0, 'relevance_score': .8}],
    [{'index': 0, 'relevance_score': .9}, {'index': 2, 'relevance_score': .8}],
    [{'index': False, 'relevance_score': .9}, {'index': 1, 'relevance_score': .8}],
    [{'index': 0, 'relevance_score': float('nan')}, {'index': 1, 'relevance_score': .8}],
    [{'index': 0, 'relevance_score': .1}, {'index': 1, 'relevance_score': .8}],
])
def test_reject_scores_that_could_corrupt_candidate_mapping(rows):
    with pytest.raises(RuntimeError):
        DashScopeRerankClient._parse_scores({'output': {'results': rows}}, 2)
