"""拉取可复现的金融与电商领域中文检索数据集（含标准 queries 与 qrels）。

示例运行：
.venv/bin/python scripts/fetch_domain_corpora.py --dataset all --queries 200 --documents 3000 --seed 42
如上游地址不可达，可传入 --endpoint https://hf-mirror.com。
临时下载文件放在系统临时目录中并在完成后自动清理，仅保留标准化抽样结果。
"""

import argparse
import hashlib
import json
from pathlib import Path
import random
import tempfile

import pyarrow.parquet as pq
import requests

PROJECT = Path(__file__).resolve().parents[1]

FINCPRG_REPO = "valuesimplex-ai-lab/FinCPRG"
FINCPRG_REVISION = "8d36ee3feaaadcddc35c2f83a40196ecde9e4fd6"
FINCPRG_NAME = "fincprg_zh_small"

ECOM_REPO = "mteb/EcomRetrieval"
ECOM_REVISION = "94a400f33e9951f2fa474c1527e29f6a99f7cfe4"
ECOM_NAME = "ecom_retrieval_zh_small"


def dump_jsonl(path: Path, rows: list[dict]) -> None:
    """将记录列表写入 JSONL 文件。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    content = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    path.write_text(content, encoding="utf-8")


def download_file(
    *,
    endpoint: str,
    repo: str,
    revision: str,
    relative_path: str,
    target_path: Path,
) -> str:
    """流式下载单个上游文件并返回其 SHA-256 摘要。"""
    url = f"{endpoint.rstrip('/')}/datasets/{repo}/resolve/{revision}/{relative_path}"
    digest = hashlib.sha256()
    with requests.get(url, stream=True, timeout=(20, 120)) as response:
        response.raise_for_status()
        with target_path.open("wb") as file:
            for block in response.iter_content(1024 * 1024):
                if not block:
                    continue
                file.write(block)
                digest.update(block)
    print(f"已下载 {repo}/{relative_path}: {target_path.stat().st_size:,} bytes", flush=True)
    return digest.hexdigest()


def build_output_paths(subset_name: str) -> dict[str, Path]:
    """生成标准化输出路径字典。"""
    return {
        "corpus": PROJECT / "docs/knowledge_base" / subset_name / "corpus.jsonl",
        "queries": PROJECT / "evals/datasets" / subset_name / "queries.jsonl",
        "qrels": PROJECT / "evals/datasets" / subset_name / "qrels.jsonl",
        "manifest": PROJECT / "docs/corpora" / subset_name / "manifest.json",
        "readme": PROJECT / "docs/corpora" / subset_name / "UPSTREAM_README.md",
    }


def check_outputs_not_exist(outputs: dict[str, Path], overwrite: bool) -> None:
    """默认保护已有子集不被静默覆盖。"""
    if not overwrite and any(path.exists() for path in outputs.values()):
        existing = [str(path.relative_to(PROJECT)) for path in outputs.values() if path.exists()]
        raise FileExistsError(f"目标文件已存在（如需覆盖请加 --overwrite）：{existing}")


def parse_fincprg_jsonl(path: Path) -> dict[str, dict]:
    """解析 FinCPRG 的 corpus.jsonl 或 queries.jsonl，过滤空文本条目。"""
    records: dict[str, dict] = {}
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            item_id = str(row.get("_id", row.get("id", ""))).strip()
            text = row.get("text")
            if not item_id or not isinstance(text, str) or not text.strip():
                continue
            records[item_id] = {
                "id": item_id,
                "text": text,
                "title": str(row.get("title") or ""),
            }
    return records


def parse_fincprg_qrels(
    path: Path,
    valid_queries: set[str],
    valid_corpus: set[str],
) -> dict[str, set[str]]:
    """解析 FinCPRG 的 TSV 格式相关性标注（自动跳过表头）。"""
    gold: dict[str, set[str]] = {}
    with path.open("r", encoding="utf-8") as file:
        for line_num, line in enumerate(file, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            parts = stripped.split("\t")
            if len(parts) < 3:
                continue
            qid, pid, raw_score = parts[0].strip(), parts[1].strip(), parts[2].strip()
            # 跳过第一行表头（如 queryid\tdocid\tscore）
            if line_num == 1 and qid.lower() in {"queryid", "query_id", "query-id"}:
                continue
            try:
                score = float(raw_score)
            except ValueError:
                continue
            if score > 0 and qid in valid_queries and pid in valid_corpus:
                gold.setdefault(qid, set()).add(pid)
    return gold


def sample_stratified_queries(
    level_qids: dict[str, list[str]],
    total_queries: int,
    rng: random.Random,
) -> tuple[list[tuple[str, str]], dict[str, int]]:
    """按层级尽量均分抽样查询；若某层不足，则由其余层级补足配额。"""
    levels = list(level_qids.keys())
    total_available = len({qid for qids in level_qids.values() for qid in qids})
    if total_available < total_queries:
        raise ValueError(f"可用唯一查询数 ({total_available}) 少于请求的 --queries ({total_queries})")

    base_quota, remainder = divmod(total_queries, len(levels))
    selected: list[tuple[str, str]] = []
    used_qids: set[str] = set()
    level_counts: dict[str, int] = {level: 0 for level in levels}

    # 第一轮：按每层基准配额抽取，优先保留稀有层级（候选池更小的层级先抽）
    sorted_levels = sorted(levels, key=lambda lv: len(level_qids[lv]))
    for idx, level in enumerate(sorted_levels):
        quota = base_quota + (1 if idx < remainder else 0)
        pool = sorted(qid for qid in level_qids[level] if qid not in used_qids)
        take = min(quota, len(pool))
        picked = rng.sample(pool, take) if take > 0 else []
        for qid in picked:
            used_qids.add(qid)
            selected.append((qid, level))
        level_counts[level] += take

    # 第二轮：如有缺口，从剩余层级均匀轮询补足
    while len(selected) < total_queries:
        progressed = False
        for level in sorted_levels:
            if len(selected) >= total_queries:
                break
            pool = sorted(qid for qid in level_qids[level] if qid not in used_qids)
            if not pool:
                continue
            qid = rng.choice(pool)
            used_qids.add(qid)
            selected.append((qid, level))
            level_counts[level] += 1
            progressed = True
        if not progressed:
            break

    if len(selected) != total_queries:
        raise RuntimeError(f"分层抽样数量异常：期望 {total_queries}，实际 {len(selected)}")

    selected.sort(key=lambda item: item[0])
    return selected, level_counts


def validate_and_write_subset(
    *,
    outputs: dict[str, Path],
    corpus_rows: list[dict],
    query_rows: list[dict],
    qrel_rows: list[dict],
    manifest: dict,
    upstream_readme: str,
    expected_docs: int,
    expected_queries: int,
) -> None:
    """统一校验一致性并落盘输出。"""
    corpus_ids = {row["id"] for row in corpus_rows}
    query_ids = {row["id"] for row in query_rows}
    qrel_qids = {row["query_id"] for row in qrel_rows}
    qrel_cids = {row["corpus_id"] for row in qrel_rows}

    assert len(corpus_rows) == expected_docs, f"文档数不符：{len(corpus_rows)} != {expected_docs}"
    assert len(query_rows) == expected_queries, f"查询数不符：{len(query_rows)} != {expected_queries}"
    assert len(corpus_ids) == len(corpus_rows), "corpus_id 存在重复"
    assert len(query_ids) == len(query_rows), "query_id 存在重复"
    assert all(row["id"] and row["text"].strip() for row in corpus_rows), "存在空文档"
    assert all(row["id"] and row["text"].strip() for row in query_rows), "存在空查询"
    assert qrel_cids <= corpus_ids, "qrels 中存在不在 corpus 中的文档 ID"
    assert qrel_qids == query_ids, "存在缺少正例标注的查询"

    dump_jsonl(outputs["corpus"], corpus_rows)
    dump_jsonl(outputs["queries"], query_rows)
    dump_jsonl(outputs["qrels"], qrel_rows)

    manifest["output_sha256"] = {
        str(outputs[key].relative_to(PROJECT)): hashlib.sha256(outputs[key].read_bytes()).hexdigest()
        for key in ("corpus", "queries", "qrels")
    }
    outputs["manifest"].parent.mkdir(parents=True, exist_ok=True)
    outputs["manifest"].write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    outputs["readme"].write_text(upstream_readme, encoding="utf-8")


def fetch_fincprg(*, endpoint: str, queries_count: int, documents_count: int, seed: int, overwrite: bool) -> dict:
    """下载并抽样标准化 FinCPRG 金融研报中文检索子集。"""
    outputs = build_output_paths(FINCPRG_NAME)
    check_outputs_not_exist(outputs, overwrite)
    rng = random.Random(seed)
    source_hashes: dict[str, str] = {}

    files = {
        "corpus": "corpus.jsonl",
        "queries": "queries.jsonl",
        "sentence_qrels": "qrels/sentence_level.tsv",
        "paragraph_qrels": "qrels/paragraph_level.tsv",
        "topic_qrels": "qrels/topic_level.tsv",
        "readme": "README.md",
    }

    with tempfile.TemporaryDirectory(prefix="deepsearch-fincprg-") as temp:
        local_paths: dict[str, Path] = {}
        for key, relative in files.items():
            target = Path(temp) / Path(relative).name
            source_hashes[relative] = download_file(
                endpoint=endpoint,
                repo=FINCPRG_REPO,
                revision=FINCPRG_REVISION,
                relative_path=relative,
                target_path=target,
            )
            local_paths[key] = target

        corpus = parse_fincprg_jsonl(local_paths["corpus"])
        queries = parse_fincprg_jsonl(local_paths["queries"])
        valid_qids = set(queries.keys())
        valid_cids = set(corpus.keys())

        level_maps = {
            "sentence": parse_fincprg_qrels(local_paths["sentence_qrels"], valid_qids, valid_cids),
            "paragraph": parse_fincprg_qrels(local_paths["paragraph_qrels"], valid_qids, valid_cids),
            "topic": parse_fincprg_qrels(local_paths["topic_qrels"], valid_qids, valid_cids),
        }

        # 合并三层标注，确保选中查询在其他层级出现的正例也不会漏标
        merged_gold: dict[str, set[str]] = {}
        for level_gold in level_maps.values():
            for qid, pids in level_gold.items():
                merged_gold.setdefault(qid, set()).update(pids)

        level_qids = {level: sorted(gold.keys()) for level, gold in level_maps.items()}
        picked_pairs, level_counts = sample_stratified_queries(level_qids, queries_count, rng)
        selected_qids = [qid for qid, _ in picked_pairs]

        positives = set().union(*(merged_gold[qid] for qid in selected_qids))
        if len(positives) > documents_count:
            raise ValueError(f"正例文档数 ({len(positives)}) 超出 --documents ({documents_count}) 预算")

        distractor_pool = sorted(valid_cids - positives)
        selected_docs = positives | set(rng.sample(distractor_pool, documents_count - len(positives)))

        corpus_rows = [corpus[pid] for pid in sorted(selected_docs)]
        query_rows = [
            {"id": qid, "text": queries[qid]["text"], "level": level}
            for qid, level in picked_pairs
        ]
        qrel_rows = [
            {"query_id": qid, "corpus_id": pid, "score": 1}
            for qid in selected_qids
            for pid in sorted(merged_gold[qid])
        ]

        manifest = {
            "dataset": FINCPRG_REPO,
            "revision": FINCPRG_REVISION,
            "domain": "金融行业",
            "seed": seed,
            "source_url": f"https://huggingface.co/datasets/{FINCPRG_REPO}",
            "download_endpoint": endpoint,
            "upstream_license": "apache-2.0",
            "upstream_stats": {
                "valid_corpus": len(corpus),
                "valid_queries": len(queries),
                "available_by_level": {lv: len(qids) for lv, qids in level_qids.items()},
            },
            "queries": len(query_rows),
            "queries_by_level": level_counts,
            "documents": len(corpus_rows),
            "qrels": len(qrel_rows),
            "distinct_positive_documents": len(positives),
            "source_sha256": source_hashes,
            "sampling": "按 sentence/paragraph/topic 分层均分抽样查询（不足由其余层补足），保留全部关联正例并随机补足负向干扰文档至预算。",
            "evaluation_unit": "保留原始 FinCPRG passage ID（D*），不重切块；其余未标注文档为随机干扰项而非严格负例。",
        }
        upstream_readme = local_paths["readme"].read_text(encoding="utf-8")
        validate_and_write_subset(
            outputs=outputs,
            corpus_rows=corpus_rows,
            query_rows=query_rows,
            qrel_rows=qrel_rows,
            manifest=manifest,
            upstream_readme=upstream_readme,
            expected_docs=documents_count,
            expected_queries=queries_count,
        )
        print(f"[FinCPRG] 完成落盘：{len(corpus_rows)} 篇文档，{len(query_rows)} 条查询（分布 {level_counts}），{len(qrel_rows)} 条 qrels", flush=True)
        return manifest


def _pick_field(row: dict, *candidates: str) -> str:
    """兼容不同 Parquet 数据集列名的字段提取函数。"""
    for key in candidates:
        if key in row and row[key] is not None:
            return str(row[key]).strip()
    raise KeyError(f"未在行中找到候选字段 {candidates}，实际键：{list(row.keys())}")


def fetch_ecom(*, endpoint: str, queries_count: int, documents_count: int, seed: int, overwrite: bool) -> dict:
    """下载并抽样标准化 EcomRetrieval 中文电商检索子集。"""
    outputs = build_output_paths(ECOM_NAME)
    check_outputs_not_exist(outputs, overwrite)
    rng = random.Random(seed)
    source_hashes: dict[str, str] = {}

    files = {
        "corpus": "corpus/dev-00000-of-00001.parquet",
        "queries": "queries/dev-00000-of-00001.parquet",
        "qrels": "data/dev-00000-of-00001.parquet",
        "readme": "README.md",
    }

    with tempfile.TemporaryDirectory(prefix="deepsearch-ecom-") as temp:
        tables: dict[str, list[dict]] = {}
        upstream_readme = ""
        for key, relative in files.items():
            target = Path(temp) / f"{key}.download"
            source_hashes[relative] = download_file(
                endpoint=endpoint,
                repo=ECOM_REPO,
                revision=ECOM_REVISION,
                relative_path=relative,
                target_path=target,
            )
            if key == "readme":
                upstream_readme = target.read_text(encoding="utf-8")
            else:
                tables[key] = pq.read_table(target).to_pylist()

        corpus: dict[str, dict] = {}
        for row in tables["corpus"]:
            pid = _pick_field(row, "_id", "id")
            text = row.get("text")
            if not pid or not isinstance(text, str) or not text.strip():
                continue
            corpus[pid] = {
                "id": pid,
                "text": text,
                "title": str(row.get("title") or ""),
            }

        queries: dict[str, dict] = {}
        for row in tables["queries"]:
            qid = _pick_field(row, "_id", "id")
            text = row.get("text")
            if not qid or not isinstance(text, str) or not text.strip():
                continue
            queries[qid] = {"id": qid, "text": text}

        gold: dict[str, set[str]] = {}
        for row in tables["qrels"]:
            qid = _pick_field(row, "query-id", "query_id", "qid")
            pid = _pick_field(row, "corpus-id", "corpus_id", "pid", "docid")
            score = float(row.get("score", 0))
            if score > 0 and qid in queries and pid in corpus:
                gold.setdefault(qid, set()).add(pid)

        eligible = sorted(qid for qid, pids in gold.items() if pids)
        if len(eligible) < queries_count:
            raise ValueError(f"可用查询数 ({len(eligible)}) 少于请求的 --queries ({queries_count})")

        selected_qids = sorted(rng.sample(eligible, queries_count))
        positives = set().union(*(gold[qid] for qid in selected_qids))
        if len(positives) > documents_count:
            raise ValueError(f"正例文档数 ({len(positives)}) 超出 --documents ({documents_count}) 预算")

        distractor_pool = sorted(corpus.keys() - positives)
        selected_docs = positives | set(rng.sample(distractor_pool, documents_count - len(positives)))

        corpus_rows = [corpus[pid] for pid in sorted(selected_docs)]
        query_rows = [queries[qid] for qid in selected_qids]
        qrel_rows = [
            {"query_id": qid, "corpus_id": pid, "score": 1}
            for qid in selected_qids
            for pid in sorted(gold[qid])
        ]

        manifest = {
            "dataset": ECOM_REPO,
            "revision": ECOM_REVISION,
            "domain": "电商行业",
            "split": "dev",
            "seed": seed,
            "source_url": f"https://huggingface.co/datasets/{ECOM_REPO}",
            "download_endpoint": endpoint,
            "upstream_stats": {
                "valid_corpus": len(corpus),
                "valid_queries": len(queries),
                "eligible_queries": len(eligible),
            },
            "queries": len(query_rows),
            "documents": len(corpus_rows),
            "qrels": len(qrel_rows),
            "distinct_positive_documents": len(positives),
            "source_sha256": source_hashes,
            "sampling": "使用 Random(seed) 从可用查询中随机抽样，保留全部正例文档并随机补足干扰文档至预算。",
            "evaluation_unit": "保留原始 EcomRetrieval passage ID，不重切块；其余未标注文档为随机干扰项而非严格负例。",
        }
        validate_and_write_subset(
            outputs=outputs,
            corpus_rows=corpus_rows,
            query_rows=query_rows,
            qrel_rows=qrel_rows,
            manifest=manifest,
            upstream_readme=upstream_readme,
            expected_docs=documents_count,
            expected_queries=queries_count,
        )
        print(f"[EcomRetrieval] 完成落盘：{len(corpus_rows)} 篇文档，{len(query_rows)} 条查询，{len(qrel_rows)} 条 qrels", flush=True)
        return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["fincprg", "ecom", "all"], default="all")
    parser.add_argument("--endpoint", default="https://huggingface.co")
    parser.add_argument("--queries", type=int, default=200)
    parser.add_argument("--documents", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.queries <= 0 or args.documents <= 0:
        parser.error("--queries 和 --documents 必须为正整数")

    if args.dataset in ("fincprg", "all"):
        fetch_fincprg(
            endpoint=args.endpoint,
            queries_count=args.queries,
            documents_count=args.documents,
            seed=args.seed,
            overwrite=args.overwrite,
        )
    if args.dataset in ("ecom", "all"):
        fetch_ecom(
            endpoint=args.endpoint,
            queries_count=args.queries,
            documents_count=args.documents,
            seed=args.seed,
            overwrite=args.overwrite,
        )


if __name__ == "__main__":
    main()
