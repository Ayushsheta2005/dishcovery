"""The ranker must not be able to read its own answers from its features or its test set."""
from __future__ import annotations

from dishcovery.labels.clicks import simulate
from dishcovery.labels.querylog import TrainQuery
from dishcovery.qu.text import normalize
from dishcovery.ranking.features import FEATURE_INDEX, FEATURES
from dishcovery.ranking.train import build_matrix, out_of_fold_history, split_queries


def _queries():
    out = []
    for d in range(60):
        for text in (f"dish{d}", f"cheap dish{d}", f"dihs{d}", f"dish{d}"):
            out.append(TrainQuery(f"q{len(out)}", text, "dish", "dish", f"dish{d}", 0.0, 0.0, "fri 19:00"))
    return out


def test_split_keeps_a_target_on_one_side():
    qs = _queries()
    part = split_queries(qs, seed=1)
    side = {"test": 0, "valid": 0, "fold": 0}
    where = {}
    for q in qs:
        side[part[q.qid][:5].rstrip("01234")] += 1
        assert where.setdefault(q.target, part[q.qid]) == part[q.qid]
    assert 0.10 < side["test"] / len(qs) < 0.20 and 0.10 < side["valid"] / len(qs) < 0.20


def test_history_holds_no_click_from_the_query_itself():
    qs = _queries()
    part = split_queries(qs, seed=1)
    docs = [f"doc{i}" for i in range(10)]
    # Every document is shown for every query, but only one is relevant to each: if a query's own
    # sessions reach its features, that document stands out.
    good = {q.qid: docs[int(q.target[4:]) % 10] for q in qs}
    imps = simulate([{"qid": q.qid, "text": q.text} for q in qs], lambda q: docs,
                    lambda q, d: 3 if good[q["qid"]] == d else 0, n_sessions=20000, seed=3)
    history = out_of_fold_history(imps, part)
    for q in qs:
        table = history(q.qid).table
        assert not any(k[0] == normalize(q.text) for k in table.pairs)


def test_unshown_candidates_are_not_labelled_irrelevant():
    c = {"qid": "q0", "text": "x", "ids": ["a", "b", "c"], "rows": [[float(i)] * len(FEATURES) for i in range(3)]}
    labels = {("q0", "a"): 0, ("q0", "c"): 2}
    X, y, groups, _ = build_matrix([c], labels, None, only_labelled=True)
    assert groups == [2] and list(y) == [0, 2] and X[1, FEATURE_INDEX["hist_ctr"]] == 2.0
