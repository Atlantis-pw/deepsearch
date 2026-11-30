"""Prepare a reproducible, officially labeled Chinese retrieval subset.

Run: .venv/bin/python scripts/fetch_t2retrieval_corpus.py
Use --endpoint https://hf-mirror.com when the upstream host is unreachable.
Only the selected subset is retained; upstream Parquet downloads are temporary.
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
REVISION = "921dd3af6e78d1ae7ee0368aa8d7eaee02c8f08e"
DATASET = "mteb/T2Retrieval"


def dump(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", default="https://huggingface.co")
    parser.add_argument("--queries", type=int, default=100)
    parser.add_argument("--documents", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.queries <= 0 or args.documents <= 0:
        parser.error("Sample sizes must be positive")
    corpus_dir = PROJECT / "docs/knowledge_base/t2retrieval_zh_small"
    eval_dir = PROJECT / "evals/datasets/t2retrieval_zh_small"
    meta_dir = PROJECT / "docs/corpora/t2retrieval_zh_small"
    outputs = [corpus_dir / "corpus.jsonl", eval_dir / "queries.jsonl", eval_dir / "qrels.jsonl", meta_dir / "manifest.json", meta_dir / "UPSTREAM_README.md"]
    if any(path.exists() for path in outputs):
        raise FileExistsError("Subset already exists; preserve it rather than silently overwrite")
    rng = random.Random(args.seed)
    source_hashes = {}
    with tempfile.TemporaryDirectory(prefix="deepsearch-t2-") as temp:
        tables = {}
        for name, relative in (("queries", "queries/dev-00000-of-00001.parquet"), ("qrels", "data/dev-00000-of-00001.parquet"), ("corpus", "corpus/dev-00000-of-00001.parquet"), ("readme", "README.md")):
            url = f"{args.endpoint.rstrip('/')}/datasets/{DATASET}/resolve/{REVISION}/{relative}"
            target = Path(temp) / (name + ".download")
            digest = hashlib.sha256()
            with requests.get(url, stream=True, timeout=(20, 120)) as response:
                response.raise_for_status()
                with target.open("wb") as file:
                    for block in response.iter_content(1024 * 1024):
                        file.write(block)
                        digest.update(block)
            source_hashes[relative] = digest.hexdigest()
            if name == "readme":
                upstream_readme = target.read_text(encoding="utf-8")
            else:
                tables[name] = pq.read_table(target).to_pylist()
            print(f"Downloaded {name}: {target.stat().st_size:,} bytes", flush=True)

        corpus = {str(row['_id']): {"id": str(row['_id']), "text": row['text'], "title": row.get('title') or ''} for row in tables['corpus']}
        queries = {str(row['_id']): {"id": str(row['_id']), "text": row['text']} for row in tables['queries']}
        gold = {}
        for row in tables['qrels']:
            qid, pid = str(row['query-id']), str(row['corpus-id'])
            if row['score'] > 0:
                gold.setdefault(qid, set()).add(pid)
        eligible = sorted(qid for qid, pids in gold.items() if qid in queries and pids <= corpus.keys())
        selected_queries = sorted(rng.sample(eligible, args.queries))
        positives = set().union(*(gold[qid] for qid in selected_queries))
        if len(positives) > args.documents:
            raise ValueError("Document budget cannot hold all positives; increase --documents")
        # Other documents are distractors, NOT verified negatives: judgments may be incomplete.
        selected_docs = positives | set(rng.sample(sorted(corpus.keys() - positives), args.documents - len(positives)))
        corpus_rows = [corpus[pid] for pid in sorted(selected_docs)]
        query_rows = [queries[qid] for qid in selected_queries]
        qrel_rows = [{"query_id": qid, "corpus_id": pid, "score": 1} for qid in selected_queries for pid in sorted(gold[qid])]
        assert all(row['text'].strip() for row in corpus_rows + query_rows)
        assert len(corpus_rows) == args.documents
        assert {row['corpus_id'] for row in qrel_rows} <= selected_docs
        manifest = {
            "dataset": DATASET, "revision": REVISION, "split": "dev", "seed": args.seed,
            "source_url": f"https://huggingface.co/datasets/{DATASET}",
            "download_endpoint": args.endpoint, "upstream_license": "apache-2.0 (dataset card)",
            "queries": len(query_rows), "documents": len(corpus_rows), "qrels": len(qrel_rows),
            "distinct_positive_documents": len(positives), "source_sha256": source_hashes,
            "sampling": "Sample sorted eligible query IDs with Python Random(seed); keep ALL judged positives, then sample other documents to budget.",
            "evaluation_unit": "Original passage ID; do not re-chunk or manually relabel. Other passages are unjudged, not confirmed negatives.",
            "limitation": "Small development subset with random distractors; not the official full benchmark. Use separate held-out queries for final tuning evaluation.",
        }
        dump(outputs[0], corpus_rows)
        dump(outputs[1], query_rows)
        dump(outputs[2], qrel_rows)
        manifest['output_sha256'] = {str(path.relative_to(PROJECT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in outputs[:3]}
        meta_dir.mkdir(parents=True, exist_ok=True)
        outputs[3].write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        outputs[4].write_text(upstream_readme, encoding='utf-8')
        print(json.dumps({key: manifest[key] for key in ('queries', 'documents', 'qrels', 'distinct_positive_documents')}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
