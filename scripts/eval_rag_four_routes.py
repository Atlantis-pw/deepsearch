"""金融研报（FinCPRG）四路检索对比评测脚本：Vector / BM25 / RRF / RRF + Rerank。

用途：
1. 使用固定随机种子从 fincprg_zh_small 抽样 30 道题（句/段/主题各 10 题）与 1,000 篇文档；
2. 写入独立 Redis 索引（不覆盖已有数据，重复运行自动跳过已入库文档）；
3. 同口径运行四路对比，记录候选 Recall@20、最终 Recall@5 / Hit@5 / MRR@5 与分阶段耗时；
4. 输出 Markdown 对比表、分层指标与典型错题详情，并保存 JSON 报告。

运行示例：
  .venv/bin/python scripts/eval_rag_four_routes.py
  .venv/bin/python scripts/eval_rag_four_routes.py --candidate-k 30 --rrf-top-k 30 --output evals/results/fincprg_four_routes_k30.json
  .venv/bin/python scripts/eval_rag_four_routes.py --all-eligible --exclude-report evals/results/fincprg_siliconflow_window_20_20.json --provider siliconflow --output evals/results/fincprg_heldout_20_20.json
"""

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import inspect
import json
import os
from pathlib import Path
import random
import statistics
import sys
import time

from dotenv import load_dotenv
from redis import Redis

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
load_dotenv(PROJECT / ".env")

from app.rag.benchmark import load_passage_chunks
from app.rag.embedder import DashScopeEmbedder
from app.rag.metrics import hit_at_k, recall_at_k, reciprocal_rank_at_k
from app.rag.models import Chunk, RetrievedChunk
from app.rag.reranker import Reranker
from app.rag.retriever import reciprocal_rank_fusion
from app.rag.runtime import open_rag_clients
from app.rag.vector_store import RedisRagStore

INDEX = "deepsearch_fincprg_eval_v1"
PREFIX = "deepsearch:fincprg:eval:v1:chunk"
DOMAIN = "fincprg_zh_small"
MAX_DOC_CHARS = 3500


def read_jsonl(path: Path) -> list[dict]:
    """读取 JSONL 文件为字典列表。"""
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def percentile(values: list[float], p: float) -> float:
    """计算百分位数（线性插值）。"""
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * p
    low = int(idx)
    high = min(low + 1, len(ordered) - 1)
    frac = idx - low
    return ordered[low] * (1 - frac) + ordered[high] * frac


def select_eval_subset(
    *,
    chunks: list[Chunk],
    queries: list[dict],
    qrels: list[dict],
    num_queries: int,
    num_documents: int,
    seed: int,
) -> tuple[list[dict], list[Chunk], dict[str, set[str]]]:
    """按 sentence/paragraph/topic 均匀抽取固定评测集，过滤超长异常文档以保证 API 稳定。"""
    rng = random.Random(seed)
    valid_chunks = {c.chunk_id: c for c in chunks if len(c.text) <= MAX_DOC_CHARS}

    gold: dict[str, set[str]] = {}
    for row in qrels:
        if row["score"] > 0 and row["corpus_id"] in valid_chunks:
            gold.setdefault(row["query_id"], set()).add(row["corpus_id"])

    by_level: dict[str, list[dict]] = {}
    for q in queries:
        if gold.get(q["id"]):
            by_level.setdefault(q.get("level", "unknown"), []).append(q)

    levels = sorted(by_level.keys())
    base_quota, rem = divmod(num_queries, len(levels))
    selected_queries: list[dict] = []
    for idx, lv in enumerate(levels):
        quota = base_quota + (1 if idx < rem else 0)
        pool = sorted(by_level[lv], key=lambda item: item["id"])
        if len(pool) < quota:
            raise ValueError(f"层级 {lv} 可用查询不足：{len(pool)} < {quota}")
        selected_queries.extend(rng.sample(pool, quota))
    selected_queries.sort(key=lambda item: item["id"])

    positives = set().union(*(gold[q["id"]] for q in selected_queries))
    if len(positives) > num_documents:
        raise ValueError(f"正例文档数 ({len(positives)}) 超过文档预算 ({num_documents})")

    distractors = sorted(set(valid_chunks.keys()) - positives)
    selected_doc_ids = positives | set(rng.sample(distractors, num_documents - len(positives)))
    selected_chunks = [valid_chunks[pid] for pid in sorted(selected_doc_ids)]
    selected_gold = {q["id"]: gold[q["id"]] for q in selected_queries}
    return selected_queries, selected_chunks, selected_gold


def select_full_eval_set(
    *,
    chunks: list[Chunk],
    queries: list[dict],
    qrels: list[dict],
    excluded_query_ids: set[str],
) -> tuple[list[dict], list[Chunk], dict[str, set[str]]]:
    """使用全部可入库段落，只保留完整标注都在索引范围内的查询。"""
    valid_chunks = sorted(
        (chunk for chunk in chunks if len(chunk.text) <= MAX_DOC_CHARS),
        key=lambda chunk: chunk.chunk_id,
    )
    valid_ids = {chunk.chunk_id for chunk in valid_chunks}
    gold: dict[str, set[str]] = {}
    for row in qrels:
        if row["score"] > 0:
            gold.setdefault(row["query_id"], set()).add(row["corpus_id"])
    selected_queries = sorted(
        (
            query for query in queries
            if query["id"] not in excluded_query_ids
            and gold.get(query["id"])
            and gold[query["id"]] <= valid_ids
        ),
        key=lambda query: query["id"],
    )
    if not selected_queries:
        raise ValueError("筛选后没有保留完整标注的查询")
    return selected_queries, valid_chunks, {query["id"]: gold[query["id"]] for query in selected_queries}


def ensure_indexed(
    *,
    client: Redis,
    embedder: DashScopeEmbedder,
    selected_chunks: list[Chunk],
    sample_digest: str,
    index_name: str,
    key_prefix: str,
) -> RedisRagStore:
    """校验索引一致性并增量写入尚未入库的文档（已入库则直接跳过）。"""
    indexes = {item.decode() if isinstance(item, bytes) else item for item in client.execute_command("FT._LIST")}
    settings_key = f"deepsearch:rag_settings:{index_name}"
    expected_settings = {
        "sample_sha256": sample_digest,
        "model": embedder.model_name,
        "dimensions": str(embedder.dim),
        "prefix": key_prefix,
        "documents": str(len(selected_chunks)),
    }
    stored = {k.decode(): v.decode() for k, v in client.hgetall(settings_key).items()}
    if stored and stored != expected_settings:
        raise ValueError(
            f"已有索引 {index_name} 的配置与当前抽样不一致：\n已有={stored}\n期望={expected_settings}"
        )
    if index_name in indexes and not stored:
        raise ValueError(f"索引 {index_name} 已存在但缺少 {settings_key} 元数据，拒绝覆盖")

    store = RedisRagStore(embedder, index_name=index_name, key_prefix=key_prefix, embedding_dimensions=embedder.dim)
    client.hset(settings_key, mapping=expected_settings)

    pending = [chunk for chunk in selected_chunks if not client.exists(f"{key_prefix}:{chunk.chunk_id}")]
    print(f"索引 {index_name}：目标 {len(selected_chunks)} 篇文档，待入库 {len(pending)} 篇", flush=True)
    for start in range(0, len(pending), 10):
        batch = pending[start : start + 10]
        keys = store.add_chunks(batch)
        assert keys == [f"{key_prefix}:{chunk.chunk_id}" for chunk in batch]
        done = min(start + 10, len(pending))
        if done % 100 == 0 or done == len(pending):
            print(f"  已向量化并入库 {done}/{len(pending)}", flush=True)

    deadline = time.monotonic() + 20
    while int(store._store.index.info()["num_docs"]) != len(selected_chunks):
        if time.monotonic() > deadline:
            raise RuntimeError(f"索引文档数未在 20 秒内达到 {len(selected_chunks)}")
        time.sleep(0.1)

    if pending:
        client.save()
        print("已完成 Redis 持久化保存。", flush=True)
    return store


def run_rrf(
    rankings: list[list[RetrievedChunk]],
    *,
    rank_const: int,
    top_k: int,
    weights: list[float] | None,
) -> list[RetrievedChunk]:
    """调用项目的 reciprocal_rank_fusion，自动兼容未来新增的 weights 参数。"""
    sig = inspect.signature(reciprocal_rank_fusion)
    kwargs: dict[str, object] = {"rank_const": rank_const, "top_k": top_k}
    if weights is not None:
        if "weights" not in sig.parameters:
            raise ValueError("当前 reciprocal_rank_fusion 尚未支持 weights 参数，请先在 app/rag/retriever.py 中实现")
        kwargs["weights"] = weights
    return reciprocal_rank_fusion(rankings, **kwargs)


def summarize_hits(hits: list[RetrievedChunk], relevant: set[str], limit: int = 5) -> list[dict]:
    """生成便于人类审查的命中详情预览。"""
    return [
        {
            "rank": idx,
            "chunk_id": hit.chunk.chunk_id,
            "score": round(hit.score, 6),
            "relevant": hit.chunk.chunk_id in relevant,
            "preview": hit.chunk.text[:160].replace("\n", " "),
        }
        for idx, hit in enumerate(hits[:limit], start=1)
    ]


def aggregate_routes(evaluations: list[dict], candidate_k: int, rrf_top_k: int, top_k: int) -> dict:
    """汇总四路平均指标与延迟分位数。"""
    n = len(evaluations)
    summary: dict[str, dict] = {}
    for route in ("vector", "bm25", "rrf", "rrf_rerank"):
        latencies = [row["routes"][route]["latency_ms"] for row in evaluations]
        item: dict[str, float | None] = {
            f"recall_at_{top_k}": round(sum(row["routes"][route][f"recall_at_{top_k}"] for row in evaluations) / n, 4),
            f"hit_at_{top_k}": round(sum(row["routes"][route][f"hit_at_{top_k}"] for row in evaluations) / n, 4),
            f"mrr_at_{top_k}": round(sum(row["routes"][route][f"mrr_at_{top_k}"] for row in evaluations) / n, 4),
            "avg_ms": round(statistics.mean(latencies), 1),
            "p50_ms": round(percentile(latencies, 0.50), 1),
            "p95_ms": round(percentile(latencies, 0.95), 1),
        }
        cand_key = f"recall_at_{rrf_top_k if route == 'rrf' else candidate_k}"
        if route in ("vector", "bm25", "rrf"):
            item["candidate_recall"] = round(
                sum(row["routes"][route][cand_key] for row in evaluations) / n, 4
            )
        else:
            item["candidate_recall"] = None
            rerank_only = [row["routes"]["rrf_rerank"]["rerank_only_ms"] for row in evaluations]
            item["rerank_only_avg_ms"] = round(statistics.mean(rerank_only), 1)
        summary[route] = item
    return summary


def print_summary_table(summary: dict, candidate_k: int, rrf_top_k: int, top_k: int) -> None:
    """在控制台打印清晰直观的 Markdown 四路对比表。"""
    labels = {
        "vector": f"Vector (k={candidate_k})",
        "bm25": f"BM25 (k={candidate_k})",
        "rrf": f"RRF (cand={rrf_top_k})",
        "rrf_rerank": f"RRF + Rerank (top={top_k})",
    }
    print("\n=== 四路检索对比汇总 ===")
    print(f"| 路线 | 候选 Recall（路线对应的 K） | 最终 Recall@{top_k} | Hit@{top_k} | MRR@{top_k} | 平均耗时(ms) | P95耗时(ms) |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for route in ("vector", "bm25", "rrf", "rrf_rerank"):
        m = summary[route]
        cand_str = f"{m['candidate_recall']:.4f}" if m["candidate_recall"] is not None else "-"
        print(
            f"| {labels[route]} | {cand_str} | {m[f'recall_at_{top_k}']:.4f} | "
            f"{m[f'hit_at_{top_k}']:.4f} | {m[f'mrr_at_{top_k}']:.4f} | {m['avg_ms']:.1f} | {m['p95_ms']:.1f} |"
        )
    rerank_avg = summary["rrf_rerank"].get("rerank_only_avg_ms")
    if rerank_avg is not None:
        print(f"注：Rerank 单阶段平均耗时 {rerank_avg:.1f} ms（其余为双路召回 + RRF 耗时）。")


def pick_case_studies(evaluations: list[dict], top_k: int, rrf_top_k: int) -> dict[str, list[dict]]:
    """自动归类典型案例，便于错题分析与面试讲解。"""
    rk = f"recall_at_{top_k}"
    ck = f"recall_at_{rrf_top_k}"
    cases: dict[str, list[dict]] = {
        "rrf_worse_than_vector_saved_by_rerank": [],
        "rrf_worse_than_vector_not_saved": [],
        "bm25_helped_over_vector": [],
        "candidate_pool_missed": [],
        "rerank_final_missed": [],
    }
    for row in evaluations:
        r_vec = row["routes"]["vector"][rk]
        r_bm25 = row["routes"]["bm25"][rk]
        r_rrf = row["routes"]["rrf"][rk]
        r_rerank = row["routes"]["rrf_rerank"][rk]
        c_rrf = row["routes"]["rrf"][ck]
        c_vec = row["routes"]["vector"][f"recall_at_{row['candidate_k']}"]

        brief = {
            "query_id": row["query_id"],
            "level": row["level"],
            "query": row["query"],
            "num_relevant": len(row["relevant_ids"]),
            "vec_r5": round(r_vec, 4),
            "bm25_r5": round(r_bm25, 4),
            "rrf_r5": round(r_rrf, 4),
            "rerank_r5": round(r_rerank, 4),
            "vec_cand_r": round(c_vec, 4),
            "rrf_cand_r": round(c_rrf, 4),
        }
        if r_rrf < r_vec and r_rerank > r_rrf:
            cases["rrf_worse_than_vector_saved_by_rerank"].append(brief)
        elif r_rrf < r_vec and r_rerank <= r_rrf:
            cases["rrf_worse_than_vector_not_saved"].append(brief)
        if r_bm25 > r_vec or c_rrf > c_vec:
            cases["bm25_helped_over_vector"].append(brief)
        if c_rrf < 1.0:
            cases["candidate_pool_missed"].append(brief)
        if r_rerank < 1.0:
            cases["rerank_final_missed"].append(brief)
    return cases


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queries", type=int, default=30)
    parser.add_argument("--documents", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--all-eligible", action="store_true",
                        help="使用全部合格段落和保留完整标注的查询，替代抽样参数")
    parser.add_argument("--exclude-report", type=Path,
                        help="在全部合格样本评测中排除该报告已经使用的查询")
    parser.add_argument("--candidate-k", type=int, default=20)
    parser.add_argument("--rrf-top-k", type=int, default=20)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--rank-const", type=int, default=60)
    parser.add_argument("--weights", type=str, default=None, help="可选，逗号分隔权重，如 0.7,0.3")
    parser.add_argument("--provider", choices=("dashscope", "siliconflow"), default="dashscope")
    parser.add_argument(
        "--output",
        type=str,
        default="evals/results/fincprg_four_routes_baseline.json",
    )
    args = parser.parse_args()

    weights = [float(x.strip()) for x in args.weights.split(",")] if args.weights else None

    chunks = load_passage_chunks(PROJECT / f"docs/knowledge_base/{DOMAIN}/corpus.jsonl", domain=DOMAIN)
    queries = read_jsonl(PROJECT / f"evals/datasets/{DOMAIN}/queries.jsonl")
    qrels = read_jsonl(PROJECT / f"evals/datasets/{DOMAIN}/qrels.jsonl")

    excluded_query_ids: set[str] = set()
    if args.exclude_report is not None:
        if not args.all_eligible:
            parser.error("--exclude-report 需要配合 --all-eligible")
        earlier = json.loads((PROJECT / args.exclude_report).read_text(encoding="utf-8"))
        if earlier["domain"] != DOMAIN:
            parser.error("--exclude-report 必须使用相同的语料")
        excluded_query_ids = {row["query_id"] for row in earlier["evaluations"]}

    if args.all_eligible:
        selected_queries, selected_chunks, selected_gold = select_full_eval_set(
            chunks=chunks, queries=queries, qrels=qrels, excluded_query_ids=excluded_query_ids,
        )
    else:
        selected_queries, selected_chunks, selected_gold = select_eval_subset(
            chunks=chunks,
            queries=queries,
            qrels=qrels,
            num_queries=args.queries,
            num_documents=args.documents,
            seed=args.seed,
        )
    sample_digest = hashlib.sha256(
        json.dumps([asdict(c) for c in selected_chunks], ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()

    index_name, key_prefix = INDEX, PREFIX
    if args.provider == "siliconflow":
        # 不同模型即使维度相同，也必须使用不同的索引和 Key 前缀。
        index_name = "deepsearch_fincprg_siliconflow_eval_v1"
        key_prefix = "deepsearch:fincprg:siliconflow:eval:v1:chunk"
    if args.all_eligible:
        index_name += "_all"
        # 把范围放在 :chunk 前，避免小样本索引的前缀同时匹配大样本的 Key。
        key_prefix = key_prefix.removesuffix(":chunk") + ":all:chunk"
        print(f"全量段落筛选后 {len(selected_chunks)} 个段落，评测使用 {len(selected_queries)} 条查询。")

    with Redis.from_url(
        os.environ["redis_url"], socket_connect_timeout=5, socket_timeout=30,
    ) as client, open_rag_clients(args.provider, max_retries=3) as (embedder, rerank_client):
        reranker = Reranker(rerank_client)
        client.ping()
        store = ensure_indexed(
            client=client,
            embedder=embedder,
            selected_chunks=selected_chunks,
            sample_digest=sample_digest,
            index_name=index_name,
            key_prefix=key_prefix,
        )

        evaluations: list[dict] = []
        for idx, q in enumerate(selected_queries, start=1):
            qid = q["id"]
            qtext = q["text"]
            relevant = selected_gold[qid]

            t0 = time.perf_counter()
            vec_hits = store.vector_search(qtext, k=args.candidate_k, domain=DOMAIN)
            vec_ms = (time.perf_counter() - t0) * 1000.0

            t1 = time.perf_counter()
            bm25_hits = store.bm25_search(qtext, k=args.candidate_k, domain=DOMAIN)
            bm25_ms = (time.perf_counter() - t1) * 1000.0

            t2 = time.perf_counter()
            rrf_hits = run_rrf(
                [vec_hits, bm25_hits],
                rank_const=args.rank_const,
                top_k=args.rrf_top_k,
                weights=weights,
            )
            fusion_ms = (time.perf_counter() - t2) * 1000.0

            t3 = time.perf_counter()
            rerank_hits = reranker.rerank(qtext, candidates=rrf_hits, top_k=args.top_k)
            rerank_only_ms = (time.perf_counter() - t3) * 1000.0

            vec_ids = [h.chunk.chunk_id for h in vec_hits]
            bm25_ids = [h.chunk.chunk_id for h in bm25_hits]
            rrf_ids = [h.chunk.chunk_id for h in rrf_hits]
            rerank_ids = [h.chunk.chunk_id for h in rerank_hits]

            row = {
                "query_id": qid,
                "level": q.get("level", "unknown"),
                "query": qtext,
                "relevant_ids": sorted(relevant),
                "candidate_k": args.candidate_k,
                "routes": {
                    "vector": {
                        f"recall_at_{args.candidate_k}": recall_at_k(vec_ids, relevant, k=args.candidate_k),
                        f"recall_at_{args.top_k}": recall_at_k(vec_ids, relevant, k=args.top_k),
                        f"hit_at_{args.top_k}": hit_at_k(vec_ids, relevant, k=args.top_k),
                        f"mrr_at_{args.top_k}": reciprocal_rank_at_k(vec_ids, relevant, k=args.top_k),
                        "latency_ms": round(vec_ms, 2),
                        "top_hits": summarize_hits(vec_hits, relevant, limit=args.top_k),
                    },
                    "bm25": {
                        f"recall_at_{args.candidate_k}": recall_at_k(bm25_ids, relevant, k=args.candidate_k),
                        f"recall_at_{args.top_k}": recall_at_k(bm25_ids, relevant, k=args.top_k),
                        f"hit_at_{args.top_k}": hit_at_k(bm25_ids, relevant, k=args.top_k),
                        f"mrr_at_{args.top_k}": reciprocal_rank_at_k(bm25_ids, relevant, k=args.top_k),
                        "latency_ms": round(bm25_ms, 2),
                        "top_hits": summarize_hits(bm25_hits, relevant, limit=args.top_k),
                    },
                    "rrf": {
                        f"recall_at_{args.rrf_top_k}": recall_at_k(rrf_ids, relevant, k=args.rrf_top_k),
                        f"recall_at_{args.top_k}": recall_at_k(rrf_ids, relevant, k=args.top_k),
                        f"hit_at_{args.top_k}": hit_at_k(rrf_ids, relevant, k=args.top_k),
                        f"mrr_at_{args.top_k}": reciprocal_rank_at_k(rrf_ids, relevant, k=args.top_k),
                        "fusion_only_ms": round(fusion_ms, 2),
                        "latency_ms": round(vec_ms + bm25_ms + fusion_ms, 2),
                        "top_hits": summarize_hits(rrf_hits, relevant, limit=args.top_k),
                    },
                    "rrf_rerank": {
                        f"recall_at_{args.top_k}": recall_at_k(rerank_ids, relevant, k=args.top_k),
                        f"hit_at_{args.top_k}": hit_at_k(rerank_ids, relevant, k=args.top_k),
                        f"mrr_at_{args.top_k}": reciprocal_rank_at_k(rerank_ids, relevant, k=args.top_k),
                        "rerank_only_ms": round(rerank_only_ms, 2),
                        "latency_ms": round(vec_ms + bm25_ms + fusion_ms + rerank_only_ms, 2),
                        "top_hits": summarize_hits(rerank_hits, relevant, limit=args.top_k),
                    },
                },
            }
            evaluations.append(row)
            print(
                f"[{idx:02d}/{len(selected_queries)}] {qid}({row['level'][:4]}, rel={len(relevant):2d}) | "
                f"R@{args.top_k}: Vec={row['routes']['vector'][f'recall_at_{args.top_k}']:.2f} "
                f"BM25={row['routes']['bm25'][f'recall_at_{args.top_k}']:.2f} "
                f"RRF={row['routes']['rrf'][f'recall_at_{args.top_k}']:.2f} "
                f"Rerank={row['routes']['rrf_rerank'][f'recall_at_{args.top_k}']:.2f} | "
                f"CandR@{args.rrf_top_k}={row['routes']['rrf'][f'recall_at_{args.rrf_top_k}']:.2f} | "
                f"total={row['routes']['rrf_rerank']['latency_ms']:.0f}ms",
                flush=True,
            )

        summary = aggregate_routes(evaluations, args.candidate_k, args.rrf_top_k, args.top_k)
        by_level_summary = {}
        for lv in sorted({row["level"] for row in evaluations}):
            subset = [row for row in evaluations if row["level"] == lv]
            by_level_summary[lv] = aggregate_routes(subset, args.candidate_k, args.rrf_top_k, args.top_k)

        cases = pick_case_studies(evaluations, args.top_k, args.rrf_top_k)
        print_summary_table(summary, args.candidate_k, args.rrf_top_k, args.top_k)

        print("\n=== 典型案例归因统计 ===")
        for key, items in cases.items():
            print(f"  - {key}: {len(items)} 题")
            for item in items[:3]:
                print(
                    f"      {item['query_id']}({item['level']}, rel={item['num_relevant']}): {item['query'][:36]} "
                    f"[Vec={item['vec_r5']}, BM25={item['bm25_r5']}, RRF={item['rrf_r5']}, Rerank={item['rerank_r5']}, RRF@cand={item['rrf_cand_r']}]"
                )

        report = {
            "kind": "fincprg_four_routes_evaluation",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "index": index_name,
            "provider": args.provider,
            "domain": DOMAIN,
            "documents": len(selected_chunks),
            "queries": len(selected_queries),
            "seed": args.seed,
            "sample_sha256": sample_digest,
            "selection": {
                "all_eligible": args.all_eligible,
                "source_documents": len(chunks),
                "source_queries": len(queries),
                "max_document_chars": MAX_DOC_CHARS,
                "excluded_query_ids": sorted(excluded_query_ids),
            },
            "params": {
                "candidate_k": args.candidate_k,
                "rrf_top_k": args.rrf_top_k,
                "top_k": args.top_k,
                "rank_const": args.rank_const,
                "weights": weights,
            },
            "models": {
                "embedding": embedder.model_name,
                "embedding_dim": embedder.dim,
                "rerank": rerank_client.model_name,
            },
            "summary": summary,
            "summary_by_level": by_level_summary,
            "case_studies": cases,
            "evaluations": evaluations,
        }

        out_path = PROJECT / args.output
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"\n评测报告已保存：{out_path}", flush=True)


if __name__ == "__main__":
    main()
