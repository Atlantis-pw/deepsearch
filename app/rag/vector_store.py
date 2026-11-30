
import os
from typing import Any

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_redis import RedisConfig, RedisVectorStore
load_dotenv()

from app.rag.models import Chunk, RetrievedChunk
from app.rag.lexical import tokenize_text
from redisvl.query.filter import Tag
from redisvl.query import TextQuery
class RedisRagStore:
    def __init__(self,
                 embeddings:Embeddings,
                 *,
                 redis_url:str|None = None,
                 index_name: str = "deepsearch_chunks",
                 key_prefix : str = "deepsearch:chunk",
                 embedding_dimensions:int =1024
                 )->None:
        
        #解析RedisURL
        resolved_url = redis_url or os.getenv("redis_url")

        if not resolved_url:
            raise ValueError("未配置 redis URL")

        redis_config = RedisConfig(
            index_name= index_name,
            redis_url= resolved_url,
            key_prefix=key_prefix,
            embedding_dimensions=embedding_dimensions,
            embedding_field="embedding",
            storage_type="hash",
            distance_metric="COSINE",
            content_field="text",
            legacy_key_format=False,
            indexing_algorithm="HNSW",
            metadata_schema=  [
                {"name":"chunk_id","type":"tag"},
                {"name":"doc_id","type":"tag"},
                {"name":"source_file","type":"tag"},
                {"name":"domain","type":"tag"},
                {"name":"page","type":"numeric"},
                {"name":"chunk_index","type":"numeric"},
                {"name":"bm25_text","type":"text","attrs":{"stemming":False}},
            ] 
        )
        self._config = redis_config
        self._store = RedisVectorStore(
            config= self._config,
            embeddings=embeddings
        )

    def add_chunks(self,chunks:list[Chunk]) -> list[str]:
        '''写入 chunks， 返回完整的redis keys'''

        if  not chunks :
            return []

        texts = [chunk.text for chunk in chunks]
        chunk_ids = [chunk.chunk_id for chunk in chunks]
        metadatas = [
                        {
                            "chunk_id": chunk.chunk_id,
                            "doc_id": chunk.doc_id,
                            "source_file": chunk.source_file,
                            "domain": chunk.domain,
                            "page": chunk.page,
                            "chunk_index": chunk.chunk_index,
                            "bm25_text": tokenize_text(chunk.text),
                        }
                        for chunk in chunks
                    ]

        return self._store.add_texts(
            texts=texts,
            metadatas=metadatas,
            keys=chunk_ids,
        )



    def vector_search(
            self,
            query:str,
            *,
            k:int = 20,
            domain : str | None = None,
    )-> list[RetrievedChunk]:

        if not query.strip():
            raise ValueError("空白查询 非法")
        if k<=0:
            raise ValueError("召回数量非法")

        filter_expr = (
        Tag("domain") == domain  if domain is not None else None
        )
        results = self._store.similarity_search_with_score(
            k=k,
            filter= filter_expr,
            query=query
        )
        return [
            RetrievedChunk(
                chunk=self._document_to_chunk(document),
                score=float(distance),
                retrieval="vector",
            )
            for document, distance in results
        ]

    @staticmethod
    def _bm25_results_to_hits(results: list[dict[str, Any]]) -> list[RetrievedChunk]:
        """Restore RedisVL text-search rows while retaining descending BM25 scores."""
        return [
            RetrievedChunk(
                chunk=RedisRagStore._document_to_chunk(
                    Document(
                        page_content=row["text"],
                        metadata={
                            name: row[name]
                            for name in (
                                "chunk_id", "doc_id", "source_file", "domain",
                                "page", "chunk_index",
                            )
                        },
                    )
                ),
                score=float(row["score"]),
                retrieval="bm25",
            )
            for row in results
        ]

    @staticmethod
    def _document_to_chunk(document: Document) -> Chunk:
        """Restore our chunk model from LangChain's text and metadata."""
        metadata = document.metadata
        return Chunk(
            chunk_id=metadata["chunk_id"],
            doc_id=metadata["doc_id"],
            source_file=metadata["source_file"],
            page=int(metadata["page"]),
            domain=metadata["domain"],
            chunk_index=int(metadata["chunk_index"]),
            text=document.page_content,
        )
        

    def bm25_search(
            self,
            query:str,
            *,
            k:int = 20,
            domain : str | None = None,
    )-> list[RetrievedChunk]:
        
        if not query.strip():
            raise ValueError("空白查询 非法")
        if k<=0:
            raise ValueError("召回数量非法")

        tokenized_query = tokenize_text(query)

        if not tokenized_query:
            return []

        filter_expr = (Tag("domain") == domain  if domain is not None else None)
        
        text_query  = TextQuery(
            text= tokenized_query,
            text_field_name="bm25_text",
            text_scorer='BM25STD',
            filter_expression=filter_expr,
            num_results= k,
            return_fields=[
                "text",
                "chunk_id",
                "doc_id",
                "source_file",
                "domain",
                "page",
                "chunk_index",
            ],
            return_score= True,
            stopwords=None,
        )

        rows = self._store.index.query(text_query)

        return self._bm25_results_to_hits(rows)
        