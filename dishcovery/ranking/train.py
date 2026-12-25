"""LambdaMART training pipeline.

1. Training queries: a synthetic query log over the corpus (eval queries excluded).
2. Candidates: the hybrid retriever's top-``depth`` per query, with features,
   collected through the real broker (so training and serving features match).
3. Labels (``ranking.label_source``):
     weak    heuristic grades from review text / category / constraint matching
     clicks  inverse-propensity-weighted clicks from PBM-simulated sessions
             (latent relevance = the weak grade; position bias eta)
4. Behavioural features come from a *separate* simulated history window.
   A query never sees clicks simulated from its own grades: its history comes from
   queries about other dishes (out of fold), as it would for a new query.
5. 70/15/15 split by what the query asks for, so "biriyani" and "cheap biryani"
   land on the same side. Early stopping uses the validation part; the reported
   score is on the test part, which nothing else reads.

None of this touches the hand-labelled evaluation set. With ``weak`` labels the
score says how well the model copies the heuristic, not how good the ranking is.
"""
from __future__ import annotations

import asyncio
import json
import os
import random
import time
from collections import Counter
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from dishcovery.config import Config
from dishcovery.data.docstore import DocStore
from dishcovery.labels.clicks import Impression, ctr_table, ipw_click_labels, save_impressions, simulate
from dishcovery.labels.querylog import TrainQuery, generate_query_log, load_query_log, save_query_log
from dishcovery.labels.weak import WeakLabeler
from dishcovery.ranking.behavior import BehaviorStore
from dishcovery.ranking.features import FEATURE_INDEX, FEATURES
from dishcovery.qu.text import normalize
from dishcovery.ranking.ltr import LTRModel, mean_ndcg


async def collect_candidates(broker, queries: Sequence[TrainQuery], depth: int, concurrency: int = 16,
                             log=print) -> List[dict]:
    from dishcovery.serving.broker import SearchParams

    sem = asyncio.Semaphore(concurrency)
    out: List[Optional[dict]] = [None] * len(queries)
    t0 = time.time()

    async def one(i: int, q: TrainQuery):
        async with sem:
            r = await broker.search(SearchParams(q=q.text, lat=q.lat, lon=q.lon, when=q.time, k=depth,
                                                 system="hybrid", return_features=True, depth=depth,
                                                 use_cache=False))
            tr = r.get("training") or {}
            out[i] = {"qid": q.qid, "text": q.text, "rows": tr.get("rows", []), "ids": tr.get("ids", [])}
            if (i + 1) % 200 == 0:
                log(f"collected {i + 1}/{len(queries)} queries ({(i + 1) / (time.time() - t0):.1f} q/s)")

    await asyncio.gather(*(one(i, q) for i, q in enumerate(queries)))
    return [c for c in out if c and c["ids"]]


def weak_grades(cands: Sequence[dict], queries: Dict[str, TrainQuery], docs: DocStore) -> Dict[Tuple[str, str], int]:
    wl = WeakLabeler(docs)
    grades = {}
    for c in cands:
        q = queries[c["qid"]]
        ctx = {"lat": q.lat, "lon": q.lon, "time": q.time}
        for did in c["ids"]:
            doc = docs.get(did)
            grades[(c["qid"], did)] = wl.grade(q.text, doc, ctx=ctx, target_type=q.target_type,
                                               target=q.target) if doc else 0
    return grades


def simulate_sessions(cands: Sequence[dict], grades: Dict[Tuple[str, str], int], n_sessions: int, eta: float,
                      noise_shuffle: float, seed: int):
    order = {c["qid"]: c["ids"] for c in cands}
    qs = [{"qid": c["qid"], "text": c["text"]} for c in cands]
    return simulate(qs, ranker=lambda q: order[q["qid"]], grader=lambda q, d: grades.get((q["qid"], d), 0),
                    n_sessions=n_sessions, eta=eta, noise_shuffle=noise_shuffle, seed=seed)


FOLDS = 5


def query_group(q: TrainQuery) -> str:
    """Queries that ask for the same thing share a group, whatever the spelling."""
    return f"{q.target_type}:{q.target}" if q.target else f"text:{normalize(q.text)}"


def split_queries(queries: Sequence[TrainQuery], seed: int) -> Dict[str, str]:
    """qid -> 'test' | 'valid' | 'fold0'..'fold4' (the training part)."""
    size: Dict[str, int] = Counter(query_group(q) for q in queries)
    groups = sorted(size)
    random.Random(seed).shuffle(groups)
    part, done = {}, 0
    for i, g in enumerate(groups):
        share = done / len(queries)
        part[g] = "test" if share < 0.15 else "valid" if share < 0.30 else f"fold{i % FOLDS}"
        done += size[g]
    return {q.qid: part[query_group(q)] for q in queries}


def out_of_fold_history(impressions: Sequence[Impression], part: Dict[str, str]) -> Callable[[str], BehaviorStore]:
    """History for a query, built only from training queries in other folds."""
    train = [i for i in impressions if part[i.qid].startswith("fold")]
    stores = {p: BehaviorStore(ctr_table([i for i in train if part[i.qid] != p])) for p in sorted(set(part.values()))}
    return lambda qid: stores[part[qid]]


def build_matrix(cands: Sequence[dict], labels: Dict[Tuple[str, str], int],
                 history: Optional[Callable[[str], BehaviorStore]], only_labelled: bool = False
                 ) -> Tuple[np.ndarray, np.ndarray, List[int], List[str]]:
    """``only_labelled`` drops candidates without a label: a result nobody was shown is unknown, not irrelevant."""
    X, y, groups, qids = [], [], [], []
    bcols = [FEATURE_INDEX[f] for f in ("hist_ctr", "hist_cvr", "doc_ctr")]
    for c in cands:
        rows = np.asarray(c["rows"], dtype=np.float64)
        if rows.ndim != 2 or rows.shape[1] != len(FEATURES):
            continue
        ids = list(c["ids"])
        if only_labelled:
            known = [j for j, d in enumerate(ids) if (c["qid"], d) in labels]
            rows, ids = rows[known], [ids[j] for j in known]
        if not ids:
            continue
        behavior = history(c["qid"]) if history is not None else None
        if behavior is not None and behavior.table is not None:
            for j, did in enumerate(ids):
                b = behavior.lookup(c["text"], did)
                rows[j, bcols] = [b.get("ctr_smoothed", 0.0), b.get("cvr_smoothed", 0.0), b.get("doc_ctr", 0.0)]
        lab = [labels.get((c["qid"], d), 0) for d in ids]
        if max(lab) == 0:
            continue  # no signal for lambdarank
        X.append(rows)
        y.extend(lab)
        groups.append(len(lab))
        qids.append(c["qid"])
    if not X:
        return np.zeros((0, len(FEATURES))), np.zeros(0), [], []
    return np.vstack(X), np.asarray(y, dtype=np.float64), groups, qids


def train_pipeline(cfg: Config, log=print) -> dict:
    from dishcovery.serving.broker import Broker
    from dishcovery.serving.gateway import load_components

    rc, lc = cfg["ranking"], cfg["labels"]
    os.makedirs(cfg.path("ltr"), exist_ok=True)
    os.makedirs(cfg.path("clicks"), exist_ok=True)
    qlog_path = cfg.path("labels", "train_queries.jsonl")
    os.makedirs(os.path.dirname(qlog_path), exist_ok=True)
    if not os.path.exists(qlog_path):
        qs = generate_query_log(cfg.docs_path, rc["train_queries"], seed=cfg["seed"],
                                eval_queries_path=cfg["eval"]["queries"])
        save_query_log(qlog_path, qs)
    queries = load_query_log(qlog_path)
    qmap = {q.qid: q for q in queries}
    depth = cfg["broker"]["rerank_depth"]

    cand_path = cfg.path("ltr", "candidates.jsonl")
    if os.path.exists(cand_path):
        cands = [json.loads(l) for l in open(cand_path)]
    else:
        qu, enc, _, _ = load_components(cfg)

        async def go():
            async with Broker(cfg, qu, enc, None, None) as b:
                return await collect_candidates(b, queries, depth, log=log)
        cands = asyncio.run(go())
        with open(cand_path, "w") as f:
            for c in cands:
                f.write(json.dumps(c) + "\n")
    log(f"{len(cands)} training queries with candidates")

    docs = DocStore(cfg.docs_path)
    grades = weak_grades(cands, qmap, docs)
    # Behavioural history (feature source) and label sessions are disjoint simulations.
    hist = simulate_sessions(cands, grades, lc["history_sessions"], lc["eta"], lc["noise_shuffle"], cfg["seed"] + 1)
    save_impressions(cfg.path("clicks", "history.jsonl"), hist)
    part = split_queries([qmap[c["qid"]] for c in cands], cfg["seed"])
    history = out_of_fold_history(hist, part)
    if rc["label_source"] == "clicks":
        sess = simulate_sessions(cands, grades, lc["label_sessions"], lc["eta"], lc["noise_shuffle"], cfg["seed"] + 2)
        save_impressions(cfg.path("clicks", "label_sessions.jsonl"), sess)
        labels = {k: int(v["grade"]) for k, v in ipw_click_labels(sess, eta=lc["eta"]).items()}
    else:
        labels = grades

    def matrix(want: str):
        return build_matrix([c for c in cands if part[c["qid"]].startswith(want)], labels, history,
                            only_labelled=rc["label_source"] == "clicks")
    Xtr, ytr, gtr, _ = matrix("fold")
    Xva, yva, gva, _ = matrix("valid")
    Xte, yte, gte, _ = matrix("test")
    log(f"train: {len(gtr)} queries / {len(ytr)} rows; valid: {len(gva)}; test: {len(gte)}")
    model = LTRModel(rc["backend"], rc.get("params") or {})
    t0 = time.time()
    model.fit(Xtr, ytr, gtr, Xva, yva, gva, log=log)
    secs = time.time() - t0
    # Baseline on the same queries: the hybrid (RRF) order.
    rrf_col = FEATURE_INDEX["rrf_score"]
    metrics = {"backend": model.backend, "label_source": rc["label_source"], "train_queries": len(gtr),
               "valid_queries": len(gva), "test_queries": len(gte), "train_seconds": round(secs, 2),
               "test_ndcg10_ltr": mean_ndcg(model.predict(Xte), yte, gte) if len(gte) else None,
               "test_ndcg10_rrf": mean_ndcg(Xte[:, rrf_col], yte, gte) if len(gte) else None,
               "valid_ndcg10_ltr": mean_ndcg(model.predict(Xva), yva, gva) if len(gva) else None,
               "valid_ndcg10_rrf": mean_ndcg(Xva[:, rrf_col], yva, gva) if len(gva) else None,
               "importance": model.importance(),
               "note": "agreement with the training labels (weak/click), not with human judgements"}
    model.meta = metrics
    model.save(cfg.path("ltr", "model.pkl"))
    with open(cfg.path("ltr", "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    log(f"LTR test NDCG@10 {metrics['test_ndcg10_ltr']:.4f} vs RRF {metrics['test_ndcg10_rrf']:.4f}"
        if len(gte) else "no test queries")
    return metrics
