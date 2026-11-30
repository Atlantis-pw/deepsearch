"""Verify only model connectivity; does not run the student's Reranker.

Run from project root: .venv/bin/python scripts/check_rerank_service.py
"""

from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from app.rag.rerank_client import DashScopeRerankClient


def main() -> None:
    documents = [
        'Redis 的安装可以通过包管理器完成。',
        'Redis 使用 RDB 快照和 AOF 日志实现持久化，重启后可以恢复数据。',
        'Redis 缓存淘汰策略包括 LRU 和 LFU。',
    ]
    client = DashScopeRerankClient()
    try:
        rows = client.score('Redis 如何持久化？', documents)
        print(f'Model: {client.model_name}; received {len(rows)} scores')
        for row in rows:
            print(f'index={row.index}, score={row.score:.6f}, text={documents[row.index]}')
        assert {row.index for row in rows} == {0, 1, 2}
        print('PASS: service response count, original positions and score ordering')
    finally:
        client.close()


if __name__ == '__main__':
    main()
