"""Rank-based fusion of retrieval results."""

from collections import defaultdict

from app.rag.models import Chunk, RetrievedChunk

from app.rag.vector_store import RedisRagStore

from app.rag.reranker import Reranker
def reciprocal_rank_fusion(
    rankings: list[list[RetrievedChunk]],
    *,
    rank_const: int = 60,
    top_k: int = 5,
) -> list[RetrievedChunk]:
  
    if rank_const <= 0:
        raise ValueError("rank_const 必须大于 0")
    if top_k <= 0:
        raise ValueError("top_k 必须大于 0")

    scores: dict[str, float] = defaultdict(float)
    chunks: dict[str, Chunk] = {}

    for ranking in rankings:
        seen: set[str] = set()
        for rank, hit in enumerate(ranking, start=1):
            chunk_id = hit.chunk.chunk_id
            if chunk_id in seen:
                continue
            seen.add(chunk_id)

            scores[chunk_id] += 1.0 / (rank_const + rank)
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
    def __init__(self,
                store:RedisRagStore,
                *,
                candidate_k:int = 20,
                top_k : int = 5,
                rank_const: int = 60,
                )->None:
        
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


    def search(self,
               query:str,
               *,
               domain:str | None = None            
               )->list[RetrievedChunk]:
        '''
        1、传入 问题
        2、调用cosin、bm25
        3、RRF 融合
        '''
        if not query.strip():
            raise ValueError("传入问题非法")

        vector_simliarity = self.store.vector_search(query=query,k = self.candidate_k,domain=domain)

        bm25_result = self.store.bm25_search(query=query,k = self.candidate_k,domain=domain)

        rankings = [vector_simliarity,bm25_result]
        
        return reciprocal_rank_fusion(rankings=rankings,rank_const=self.rank_const,top_k=self.top_k)
    
class RerankingRetriever:
    def __init__(self,
                 hybrid:HybridRetriever,
                 reranker:Reranker,
                 *,
                 top_k:int = 5
                 )->None:
        if top_k <=0:
            raise ValueError("top_k 必须大于 0")

        self.top_k = top_k
        self.rrf = hybrid
        self.reank = reranker
    def search(
            self,
            query:str,
            *,
            domain:str | None = None
    )->list[RetrievedChunk]:

        if not query.strip():
            raise ValueError("输入不合法")
        rrf_ = self.rrf.search(query=query,domain=domain)
        return self.reank.rerank(query=query,candidates=rrf_,top_k=self.top_k)