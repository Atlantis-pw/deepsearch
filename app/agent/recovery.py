import json

from requests.exceptions import (
    ConnectionError as RequestsConnectionError,
    HTTPError,
    SSLError,
    Timeout as RequestsTimeout,
)
from tavily.errors import TimeoutError as TavilyTimeoutError


def should_retry_search_error(exc: Exception) -> bool:
    """判断网络搜索异常是否允许进行有限重试。"""
    if isinstance(exc, SSLError):
        return False

    if isinstance(
        exc,
        (
            RequestsConnectionError,
            RequestsTimeout,
            TavilyTimeoutError,
        ),
    ):
        return True

    elif isinstance(exc, HTTPError):
        response = exc.response
        if response is None:
            return False

        if response.status_code in [408, 429, 500, 502, 503, 504]:
            return True

        return False

    return False


def format_search_failure(exc: Exception) -> str:
    """给模型提供安全的失败反馈，异常原文可能含请求地址或敏感配置。"""
    return json.dumps({
        "status": "error",
        "service": "internet_search",
        "error_type": type(exc).__name__,
        "message": "网络搜索失败，本次工具调用已结束。请基于已有证据处理，并如实说明检索失败。",
    }, ensure_ascii=False)
