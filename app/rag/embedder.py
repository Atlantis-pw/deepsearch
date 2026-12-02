"""LangChain-compatible embedding clients for DashScope's OpenAI endpoint."""

import os
from collections.abc import Sequence

from dotenv import find_dotenv, load_dotenv
from langchain_core.embeddings import Embeddings
from openai import AsyncOpenAI, OpenAI


DASHSCOPE_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
VALID_DIMS = {1024, 768, 512}


load_dotenv(find_dotenv())


class DashScopeEmbedder(Embeddings):
    """DashScope embedding implementation with sync and async methods."""

    def __init__(
        self,
        model_name: str = "text-embedding-v4",
        dim: int = 1024,
        batch_size: int = 10,
        base_url: str = DASHSCOPE_BASE_URL,
        api_key: str | None = None,
        timeout: float = 60.0,
        max_retries: int = 5,
    ) -> None:
        if dim not in VALID_DIMS:
            raise ValueError(f"dim 必须是 {sorted(VALID_DIMS)} 之一")
        if not 1 <= batch_size <= 10:
            raise ValueError("batch_size 必须在 1 到 10 之间")

        resolved_api_key = api_key or os.getenv("qwen_emb_api")
        if not resolved_api_key:
            raise ValueError("缺少 DashScope API Key：请设置环境变量 qwen_emb_api")

        self.model_name = model_name
        self.dim = dim
        self.batch_size = batch_size
        self._client = OpenAI(
            api_key=resolved_api_key,
            timeout=timeout,
            base_url=base_url,
            max_retries=max_retries,
        )
        self._async_client = AsyncOpenAI(
            api_key=resolved_api_key,
            timeout=timeout,
            base_url=base_url,
            max_retries=max_retries,
        )

    @staticmethod
    def _validate_texts(texts: Sequence[str]) -> None:
        if any(not isinstance(text, str) for text in texts):
            raise TypeError("texts 中的每一项都必须是字符串")
        if any(not text.strip() for text in texts):
            raise ValueError("待向量化文本不能为空")

    def _request_kwargs(self, batch: list[str]) -> dict[str, object]:
        return {
            "model": self.model_name,
            "input": batch,
            "dimensions": self.dim,
            "encoding_format": "float",
        }

    def _extract_embeddings(
        self, response: object, expected_count: int
    ) -> list[list[float]]:
        data = sorted(response.data, key=lambda item: item.index)  # type: ignore[attr-defined]
        if len(data) != expected_count:
            raise RuntimeError(
                f"Embedding 返回数量异常：期望 {expected_count}，实际 {len(data)}"
            )

        embeddings = [list(item.embedding) for item in data]
        if any(len(embedding) != self.dim for embedding in embeddings):
            raise RuntimeError(f"Embedding 返回维度与配置的 {self.dim} 不一致")
        return embeddings

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Synchronously embed documents for LangChain vector stores."""
        if not texts:
            return []
        self._validate_texts(texts)

        embeddings: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            response = self._client.embeddings.create(**self._request_kwargs(batch))
            embeddings.extend(self._extract_embeddings(response, len(batch)))
        return embeddings

    def embed_query(self, text: str) -> list[float]:
        """Synchronously embed one query."""
        self._validate_texts([text])
        return self.embed_documents([text])[0]

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        """Asynchronously embed documents with the native async client."""
        if not texts:
            return []
        self._validate_texts(texts)

        embeddings: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            response = await self._async_client.embeddings.create(
                **self._request_kwargs(batch)
            )
            embeddings.extend(self._extract_embeddings(response, len(batch)))
        return embeddings

    async def aembed_query(self, text: str) -> list[float]:
        """Asynchronously embed one query."""
        self._validate_texts([text])
        return (await self.aembed_documents([text]))[0]

    def close(self) -> None:
        """Close the synchronous HTTP connection pool."""
        self._client.close()

    async def aclose(self) -> None:
        """Close both HTTP connection pools."""
        self._client.close()
        await self._async_client.close()



class SiliconFlowEmbedder(DashScopeEmbedder):
    """复用同步和异步的 Embedding 客户端，使用 BGE-M3 的固定维度。"""

    def __init__(self, *, api_key: str, timeout: float = 45, max_retries: int = 2) -> None:
        if not api_key.strip():
            raise ValueError("缺少 SILICONFLOW_API_KEY")
        super().__init__(
            model_name="BAAI/bge-m3",
            dim=1024,
            base_url="https://api.siliconflow.cn/v1",
            api_key=api_key,
            timeout=timeout,
            max_retries=max_retries,
        )

    def _request_kwargs(self, batch: list[str]) -> dict[str, object]:
        # BGE-M3 不接受 dimensions 参数，返回值仍由基类校验为 1024 维。
        return {"model": self.model_name, "input": batch, "encoding_format": "float"}
