"""Learning exercise: map provider scores back to our retrieved chunks."""

from app.rag.models import RetrievedChunk
from app.rag.rerank_client import DashScopeRerankClient


class Reranker:
    def __init__(self, client: DashScopeRerankClient) -> None:
        self.client = client

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        *,
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        
        if not query.strip():
            raise ValueError("输入不合法")

        if top_k<=0:
            raise ValueError("k不合法")

        if not candidates:
            return []
    
        

        documents =  [ c.chunk.text for c in candidates]

        results = self.client.score(query,documents=documents)

        results = results[:top_k]
        return [
            RetrievedChunk(
                chunk= candidates[ind.index].chunk,
                score= ind.score,
                retrieval="rerank"
            )

            for ind in results
        ]
        