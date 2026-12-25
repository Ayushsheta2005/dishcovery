"""Ranking quality on human judgements: the WANDS product-search dataset.

The food corpus has no human relevance labels, and training and testing on the
same heuristic says nothing about quality. WANDS (Wayfair, ECIR 2022, MIT licence)
has 480 real queries, 42,994 products and 233,448 human judgements, so this runs
the same engine and the same learning-to-rank code on it. It is furniture, not
food: it measures the text, vector, fusion and ranking stages. Query understanding,
delivery zones and opening hours play no part.

    python -m dishcovery.experiments.wands --data data/raw/wands --work work/wands

``--data`` needs product.csv, query.csv and label.csv from
https://github.com/wayfair/WANDS/tree/main/dataset. Grades: Exact 2, Partial 1,
Irrelevant 0; results nobody judged count as irrelevant and ``judged@10`` shows
how many there were. LambdaMART is scored by 5-fold cross-validation over queries,
so no query is ranked by a model that saw its judgements. With Elasticsearch
running, ``--es URL`` adds it with default analyzers and a plain multi_match.
"""
from __future__ import annotations

import argparse
import base64
import csv
import json
import os
import random
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from dishcovery.config import REPO_ROOT
from dishcovery.embed.encoders import load_encoder
from dishcovery.eval.report import evaluate_and_report
from dishcovery.ranking.fusion import rrf
from dishcovery.ranking.ltr import NumpyLambdaMART, lightgbm_available
from dishcovery.serving.cluster import _wait_http, binary

GRADES = {"Exact": 2, "Partial": 1, "Irrelevant": 0}
FIELDS = ["name", "product_class", "category", "description", "features"]
SCHEMA = {
    "text_fields": [
        {"name": "name", "analyzer": "standard", "weight": 3.0, "positions": True},
        {"name": "product_class", "analyzer": "standard", "weight": 2.0},
        {"name": "category", "analyzer": "standard", "weight": 1.0},
        {"name": "description", "analyzer": "standard", "weight": 0.8},
        {"name": "features", "analyzer": "standard", "weight": 0.5},
    ],
    "keyword_fields": [],
    "numeric_fields": [{"name": "rating"}, {"name": "review_count"}],
    "stored_fields": ["id", "name"],
    "geo": {"cover_res": 7, "point_res": 8},
    "bm25": {"k1": 1.2, "b": 0.75},
}
DEPTH = 100
FOLDS = 5


def _rows(path: str) -> List[dict]:
    csv.field_size_limit(sys.maxsize)
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def _num(x: Optional[str]) -> float:
    try:
        v = float(x or 0)
        return v if v == v else 0.0
    except ValueError:
        return 0.0


def load(data: str) -> Tuple[List[dict], Dict[str, str], Dict[str, str], Dict[str, Dict[str, int]]]:
    """(products as engine documents, qid -> text, qid -> class, qid -> product id -> grade)"""
    docs = [{"id": r["product_id"], "restaurant_id": r["product_id"], "type": "product", "name": r["product_name"] or "",
             "product_class": r.get("product_class") or "",
             "category": (r.get("category hierarchy") or "").replace("/", " "),
             "description": r.get("product_description") or "",
             "features": re.sub(r"[|:]", " ", r.get("product_features") or ""),
             "rating": _num(r.get("average_rating")), "review_count": _num(r.get("review_count"))}
            for r in _rows(os.path.join(data, "product.csv"))]
    queries = _rows(os.path.join(data, "query.csv"))
    qrels: Dict[str, Dict[str, int]] = {}
    for r in _rows(os.path.join(data, "label.csv")):
        g = GRADES[r["label"]]
        q = qrels.setdefault(r["query_id"], {})
        q[r["product_id"]] = max(g, q.get(r["product_id"], 0))
    return (docs, {r["query_id"]: r["query"] for r in queries},
            {r["query_id"]: r.get("query_class") or "none" for r in queries}, qrels)


def _post(url: str, body: dict) -> dict:
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())


def _index(docs: Sequence[dict], work: str, model: str, device: Optional[str]) -> str:
    enc = load_encoder(model, device=device)
    schema = os.path.join(work, "schema.json")
    with open(schema, "w") as f:
        json.dump(dict(SCHEMA, vector_dim=enc.dim), f)
    docs_path, vec_path, out = (os.path.join(work, x) for x in ("docs.jsonl", "embeddings.f32", "index"))
    with open(docs_path, "w") as f:
        f.writelines(json.dumps(d) + "\n" for d in docs)
    with open(vec_path, "wb") as f:
        for i in range(0, len(docs), 512):
            texts = [f"{d['name']}. {d['product_class']}. {d['description'][:300]}" for d in docs[i:i + 512]]
            f.write(np.ascontiguousarray(enc.encode(texts), dtype="<f4").tobytes())
    shutil.rmtree(out, ignore_errors=True)
    subprocess.run([binary("dishcovery-indexer"), "--docs", docs_path, "--vectors", vec_path, "--schema", schema,
                    "--out", out, "--shard", "0", "--num-shards", "1", "--max-segments", "1"],
                   check=True, capture_output=True)
    return out


def _retrieve(url: str, queries: Dict[str, str], enc) -> Tuple[Dict[str, Dict[str, List[str]]], Dict[str, tuple]]:
    """Runs per system, and per query the candidate ids with their feature rows."""
    runs: Dict[str, Dict[str, List[str]]] = {"bm25": {}, "vector": {}, "hybrid": {}}
    cands = {}
    names: List[str] = []
    for qid, text in queries.items():
        terms = [{"text": t, "weight": 1.0, "group": i} for i, t in enumerate(text.split())]
        vec = base64.b64encode(np.asarray(enc.encode_query(text), dtype="<f4").tobytes()).decode()
        r = _post(url + "/search", {"terms": terms, "paths": {"bm25": {"k": DEPTH}, "vector": {
            "k": DEPTH, "vector_b64": vec, "brute_force_max": 1 << 30}}})
        hits = {p: [(h[0], h[1]) for h in r["paths"][p]["hits"]] for p in ("bm25", "vector")}
        fused = rrf(hits)
        pool = [d for d, _ in fused]
        if not pool:
            for s in runs:
                runs[s][qid] = []
            continue
        f = _post(url + "/features", {"ctx": r["ctx"], "terms": terms, "vector_b64": vec, "docs": pool,
                                      "include_stored": False})
        id_of = dict(zip(pool, f["ids"]))
        names = f["names"]
        for p in ("bm25", "vector"):
            runs[p][qid] = [id_of[d] for d in hits[p]]
        runs["hybrid"][qid] = [id_of[d] for d in pool][:DEPTH]
        rank = {p: {d: i + 1 for i, d in enumerate(hits[p])} for p in hits}
        X = [row + [score, 1.0 / rank["bm25"].get(d, 10 * DEPTH), 1.0 / rank["vector"].get(d, 10 * DEPTH)]
             for row, (d, score) in zip(f["rows"], fused)]
        # Food-only features (distance, opening hours, ...) are missing here.
        cands[qid] = (f["ids"], np.nan_to_num(np.asarray(X, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0))
    return runs, dict(cands, names=names)


def _ranker():
    if lightgbm_available():
        import lightgbm as lgb
        return lgb.LGBMRanker(objective="lambdarank", n_estimators=300, learning_rate=0.05, num_leaves=31,
                              min_child_samples=50, verbose=-1, random_state=0), "lightgbm"
    return NumpyLambdaMART(n_trees=100, learning_rate=0.1, max_leaf_nodes=15, min_samples_leaf=50), "numpy"


def cross_validate(cands: Dict[str, tuple], qrels: Dict[str, Dict[str, int]], seed: int = 0) -> Tuple[Dict, str]:
    """Rank every query with a model trained on the other folds' queries (fixed settings, no tuning)."""
    qids = sorted(cands)
    random.Random(seed).shuffle(qids)
    run, backend = {}, ""
    for k in range(FOLDS):
        train = [q for i, q in enumerate(qids) if i % FOLDS != k]
        X = np.vstack([cands[q][1] for q in train])
        y = np.concatenate([[qrels.get(q, {}).get(d, 0) for d in cands[q][0]] for q in train]).astype(float)
        model, backend = _ranker()
        groups = [len(cands[q][0]) for q in train]
        if backend == "lightgbm":
            model.fit(X, y, group=groups)
        else:
            model.fit(X, y, groups, log=lambda *_: None)
        for q in qids[k::FOLDS]:
            ids, rows = cands[q]
            run[q] = [ids[i] for i in np.argsort(-np.asarray(model.predict(rows)), kind="stable")][:DEPTH]
    return run, backend


def _elasticsearch(url: str, docs: Sequence[dict], queries: Dict[str, str]) -> Dict[str, List[str]]:
    from dishcovery.baselines.es import ElasticBaseline

    es = ElasticBaseline(url, "wands")
    es.wait()
    try:
        es._req("DELETE", "/wands")
    except RuntimeError:
        pass
    es._req("PUT", "/wands", {"settings": {"number_of_shards": 1, "number_of_replicas": 0},
                              "mappings": {"properties": {f: {"type": "text"} for f in FIELDS}}})
    for i in range(0, len(docs), 2000):
        lines = []
        for d in docs[i:i + 2000]:
            lines += [json.dumps({"index": {"_id": d["id"]}}), json.dumps({f: d[f] for f in FIELDS})]
        r = es._req("POST", "/wands/_bulk", "\n".join(lines) + "\n", ndjson=True)
        if r.get("errors"):
            raise RuntimeError("Elasticsearch rejected documents")
    es._req("POST", "/wands/_refresh")
    run = {}
    for qid, text in queries.items():
        r = es._req("POST", "/wands/_search", {"size": DEPTH, "_source": False, "query": {
            "multi_match": {"query": text, "fields": FIELDS}}})
        run[qid] = [h["_id"] for h in r["hits"]["hits"]]
    return run


def run(data: str, work: str, model: str = "sentence-transformers/all-MiniLM-L6-v2", port: int = 7190,
        es_url: Optional[str] = None, device: Optional[str] = None, log=print) -> dict:
    os.makedirs(work, exist_ok=True)
    docs, queries, classes, qrels = load(data)
    log(f"{len(docs)} products, {len(queries)} queries, {sum(map(len, qrels.values()))} judgements")
    t0 = time.time()
    index = _index(docs, work, model, device)
    log(f"indexed in {time.time() - t0:.0f} s")
    with open(os.path.join(work, "shard.log"), "w") as lf:
        shard = subprocess.Popen([binary("dishcovery-shard"), "--index", index, "--schema",
                                  os.path.join(work, "schema.json"), "--port", str(port), "--host", "127.0.0.1",
                                  "--read-only"], stdout=lf, stderr=lf)
    try:
        if not _wait_http(f"http://127.0.0.1:{port}/health", 60):
            raise RuntimeError(f"shard did not start; see {work}/shard.log")
        runs, cands = _retrieve(f"http://127.0.0.1:{port}", queries, load_encoder(model, device="cpu"))
    finally:
        shard.terminate()
        shard.wait()
    names = cands.pop("names")
    runs["ltr"], backend = cross_validate(cands, qrels)
    if es_url:
        runs = {"es_oob": _elasticsearch(es_url, docs, queries), **runs}
    report = evaluate_and_report(
        runs, qrels, baseline="bm25", metrics=("ndcg@10", "mrr", "recall@100", "judged@10"), qid_to_class=classes,
        label_source="hand", md_path=os.path.join(work, "report.md"), json_path=os.path.join(work, "report.json"),
        title=f"WANDS (human judgements); LambdaMART backend: {backend}, {FOLDS}-fold by query")
    with open(os.path.join(work, "features.json"), "w") as f:
        json.dump(names + ["rrf_score", "bm25_rr", "vector_rr"], f)
    log(open(os.path.join(work, "report.md")).read())
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default=os.path.join(REPO_ROOT, "data/raw/wands"))
    ap.add_argument("--work", default=os.path.join(REPO_ROOT, "work/wands"))
    ap.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--port", type=int, default=7190)
    ap.add_argument("--es")
    a = ap.parse_args()
    run(a.data, a.work, a.model, a.port, a.es)


if __name__ == "__main__":
    main()
