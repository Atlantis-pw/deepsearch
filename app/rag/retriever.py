"""基于排名的多路召回融合与重排序检索封装。"""

from collections import defaultdict
import logging
import math

from app.rag.models import Chunk, RetrievedChunk
from app.rag.reranker import Reranker
from app.rag.vector_store import RedisRagStore

logger = logging.getLogger(__name__)


def _validate_weights(weights: list[float] | tuple[float, ...], expected_len: int) -> list[float]:
    """校验多路融合权重：长度匹配且每项为有限正数。"""
    if len(weights) != expected_len:
        raise ValueError(f"weights 长度 ({len(weights)}) 必须与召回路数 ({expected_len}) 一致")
    validated: list[float] = []
    for w in weights:
        if isinstance(w, bool) or not isinstance(w, (int, float)) or not math.isfinite(w) or w <= 0:
            raise ValueError("weights 中的每一项都必须是大于 0 的有限数值")
        validated.append(float(w))
    return validated


def reciprocal_rank_fusion(
    rankings: list[list[RetrievedChunk]],
    *,
    rank_const: int = 60,
    top_k: int = 5,
    weights: list[float] | tuple[float, ...] | None = None,
) -> list[RetrievedChunk]:
    """对多路召回结果做（可选加权的）倒数排名融合（RRF）。"""
    if rank_const <= 0:
        raise ValueError("rank_const 必须大于 0")
    if top_k <= 0:
        raise ValueError("top_k 必须大于 0")

    route_weights = (
        [1.0] * len(rankings)
        if weights is None
        else _validate_weights(weights, len(rankings))
    )

    scores: dict[str, float] = defaultdict(float)
    chunks: dict[str, Chunk] = {}

    for ranking, weight in zip(rankings, route_weights):
        seen: set[str] = set()
        for rank, hit in enumerate(ranking, start=1):
            chunk_id = hit.chunk.chunk_id
            if chunk_id in seen:
                continue
            seen.add(chunk_id)

            scores[chunk_id] += weight / (rank_const + rank)
            chunks[chunk_id] = hit.chunk

    results = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    selected = results[:top_k]
    return [
        RetrievedChunk(
            chunk=chunks[chunk_id],
            score=score,
            retrieval="rrf",
        )
        for chunk_id, score in selected
    ]


class HybridRetriever:
    def __init__(
        self,
        store: RedisRagStore,
        *,
        candidate_k: int = 20,
        top_k: int = 5,
        rank_const: int = 60,
        weights: list[float] | tuple[float, ...] | None = None,
    ) -> None:
        if candidate_k <= 0:
            raise ValueError("candidate_k 必须大于 0")
        if top_k <= 0:
            raise ValueError("top_k 必须大于 0")
        if rank_const <= 0:
            raise ValueError("rank_const 必须大于 0")

        self.store = store
        self.candidate_k = candidate_k
        self.top_k = top_k
        self.rank_const = rank_const
        self.weights = None if weights is None else _validate_weights(weights, 2)

    def search(
        self,
        query: str,
        *,
        domain: str | None = None,
    ) -> list[RetrievedChunk]:
        """执行向量召回与 BM25 召回，并通过（可选加权）RRF 融合。"""
        if not query.strip():
            raise ValueError("传入问题非法")

        vector_similarity = self.store.vector_search(query=query, k=self.candidate_k, domain=domain)
        bm25_result = self.store.bm25_search(query=query, k=self.candidate_k, domain=domain)

        rankings = [vector_similarity, bm25_result]
        return reciprocal_rank_fusion(
            rankings=rankings,
            rank_const=self.rank_const,
            top_k=self.top_k,
            weights=self.weights,
        )


class RerankingRetriever:
    def __init__(
        self,
        hybrid: HybridRetriever,
        reranker: Reranker,
        *,
        top_k: int = 5,
        fallback_on_error: bool = True,
    ) -> None:
        if top_k <= 0:
            raise ValueError("top_k 必须大于 0")

        self.top_k = top_k
        self.rrf = hybrid
        self.reank = reranker
        self.fallback_on_error = fallback_on_error

    def search(
        self,
        query: str,
        *,
        domain: str | None = None,
    ) -> list[RetrievedChunk]:
        """先混合召回再重排；重排服务异常时可按配置回退至 RRF Top-K。"""
        if not query.strip():
            raise ValueError("输入不合法")

        rrf_candidates = self.rrf.search(query=query, domain=domain)
        if not rrf_candidates:
            return []

        try:
            return self.reank.rerank(query=query, candidates=rrf_candidates, top_k=self.top_k)
        except RuntimeError as exc:
            if not self.fallback_on_error:
                raise
            # 仅记录异常类型，避免在日志中暴露密钥、候选原文或服务端原始响应。
            logger.warning("重排服务不可用，已回退至 RRF Top-%d，异常类型：%s", self.top_k, type(exc).__name__)
            return [
                RetrievedChunk(
                    chunk=hit.chunk,
                    score=hit.score,
                    retrieval="rrf_fallback",
                )
                for hit in rrf_candidates[: self.top_k]
            ]