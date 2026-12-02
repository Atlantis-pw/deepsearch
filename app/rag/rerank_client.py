"""
API reference: https://help.aliyun.com/zh/model-studio/text-rerank-api
"""

from dataclasses import dataclass
import math
import os
import re

from dotenv import find_dotenv, load_dotenv
import requests


DEFAULT_ENDPOINT = 'https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank'


@dataclass(frozen=True)
class RerankScore:
    # Zero-based position in the input documents, NOT a chunk ID or new rank.
    index: int
    score: float


class DashScopeRerankClient:
    def __init__(self, *, api_key: str | None = None,
                 model_name: str | None = None, endpoint: str | None = None,
                 timeout: float = 45.0) -> None:
        load_dotenv(find_dotenv())
        key = api_key or os.getenv('qwen_rerank_api') or os.getenv('qwen_emb_api')
        if not key:
            raise ValueError('缺少百炼 Key：设置 qwen_rerank_api 或 qwen_emb_api')
        if timeout <= 0:
            raise ValueError('timeout 必须大于 0')
        self.model_name = model_name or os.getenv('qwen_rerank_model') or 'qwen3-rerank'
        self.endpoint = endpoint or os.getenv('qwen_rerank_url') or DEFAULT_ENDPOINT
        self.timeout = timeout
        self._session = requests.Session()
        self._session.headers.update({'Authorization': f'Bearer {key}'})

    def _request_payload(self, query: str, documents: list[str]) -> dict[str, object]:
        return {
            'model': self.model_name,
            'input': {'query': query, 'documents': documents},
            'parameters': {'top_n': len(documents), 'return_documents': False},
        }

    def score(self, query: str, documents: list[str]) -> list[RerankScore]:
        """Return all documents in descending relevance order.

        Example: [RerankScore(index=2, score=.9), ...] means the original
        documents[2] is ranked first. No documents means no HTTP request.
        """
        if not isinstance(query, str) or not query.strip():
            raise ValueError('query 不能为空')
        if not documents:
            return []
        if any(not isinstance(text, str) or not text.strip() for text in documents):
            raise ValueError('documents 必须是非空白字符串列表')
        if len(documents) > 500:
            raise ValueError('单次最多传入 500 条候选文本')
        payload = self._request_payload(query, documents)
        try:
            response = self._session.post(self.endpoint, json=payload, timeout=self.timeout)
        except requests.RequestException:
            raise RuntimeError('Rerank 网络请求失败，请检查网络或服务地址') from None
        try:
            body = response.json()
        except ValueError:
            raise RuntimeError(f'Rerank 返回非 JSON 响应，HTTP {response.status_code}') from None
        if not isinstance(body, dict):
            raise RuntimeError('Rerank 响应必须是 JSON 对象')
        if not response.ok or body.get('code'):
            # Do not expose credentials, candidate text or a raw response body.
            code = str(body.get('code', 'UnknownError'))
            safe_code = code if re.fullmatch(r'[A-Za-z0-9_.-]{1,100}', code) else 'ProviderError'
            raise RuntimeError(f'Rerank 请求失败：HTTP {response.status_code}, code={safe_code}')
        return self._parse_scores(body, len(documents))

    @staticmethod
    def _response_rows(body: dict) -> object:
        return body['output']['results']

    @classmethod
    def _parse_scores(cls, body: dict, count: int) -> list[RerankScore]:
        try:
            rows = cls._response_rows(body)
            if not isinstance(rows, list) or len(rows) != count:
                raise ValueError('返回数量不匹配')
            scores = []
            seen = set()
            previous = float('inf')
            for row in rows:
                index, value = row['index'], row['relevance_score']
                if type(index) is not int or not 0 <= index < count or index in seen:
                    raise ValueError('索引重复、越界或类型错误')
                if type(value) not in (float, int) or not math.isfinite(value) or not 0 <= value <= 1:
                    raise ValueError('相关性分数非法')
                if value > previous:
                    raise ValueError('返回结果未按相关性降序排列')
                seen.add(index)
                previous = value
                scores.append(RerankScore(index=index, score=float(value)))
            return scores
        except (KeyError, TypeError, ValueError):
            raise RuntimeError('Rerank 响应结构、索引或分数不符合约定') from None

    def close(self) -> None:
        self._session.close()



class SiliconFlowRerankClient(DashScopeRerankClient):
    """适配硅基流动的请求和响应，复用候选索引、分数及异常校验。"""

    def __init__(self, *, api_key: str, timeout: float = 45) -> None:
        if not api_key.strip():
            raise ValueError("缺少 SILICONFLOW_API_KEY")
        super().__init__(
            api_key=api_key,
            model_name="BAAI/bge-reranker-v2-m3",
            endpoint="https://api.siliconflow.cn/v1/rerank",
            timeout=timeout,
        )

    def _request_payload(self, query: str, documents: list[str]) -> dict[str, object]:
        return {
            "model": self.model_name,
            "query": query,
            "documents": documents,
            "top_n": len(documents),
            "return_documents": False,
        }

    @staticmethod
    def _response_rows(body: dict) -> object:
        return body["results"]
