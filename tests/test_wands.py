"""The public-dataset evaluation, end to end on a tiny file in the same format."""
from __future__ import annotations

import csv
import socket

import pytest

from dishcovery.serving.cluster import binary

KINDS = ["sofa", "lamp", "table", "rug", "mirror", "shelf"]
COLOURS = ["red", "blue", "green", "white", "black"]


def _write(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(header)
        w.writerows(rows)


@pytest.fixture
def data(tmp_path):
    products, labels, queries, pid = [], [], [], 0
    for kind in KINDS:
        for colour in COLOURS:
            for n in range(4):
                products.append([pid, f"{colour} {kind} {n}", kind.title(), f"Home / {kind}", f"A {colour} {kind}, \"nice\"",
                                 f"colour:{colour}|material:wood", 3, "" if n else 4.5, 3])
                pid += 1
    for q, (kind, colour) in enumerate((k, c) for k in KINDS for c in COLOURS[:2]):
        queries.append([q, f"{colour} {kind}", kind.title()])
        for p in products:
            grade = "Exact" if p[1].startswith(f"{colour} {kind}") else "Partial" if kind in p[1] else "Irrelevant"
            labels.append([len(labels), q, p[0], grade])
    _write(tmp_path / "product.csv", ["product_id", "product_name", "product_class", "category hierarchy",
                                      "product_description", "product_features", "rating_count", "average_rating",
                                      "review_count"], products)
    _write(tmp_path / "query.csv", ["query_id", "query", "query_class"], queries)
    _write(tmp_path / "label.csv", ["id", "query_id", "product_id", "label"], labels)
    return tmp_path


def test_wands_pipeline(data, tmp_path):
    try:
        binary("dishcovery-shard")
    except FileNotFoundError:
        pytest.skip("the C++ engine is not built")
    from dishcovery.experiments import wands

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    wands.run(str(data), str(tmp_path / "work"), model="hashing", port=port, log=lambda *_: None)
    md = (tmp_path / "work" / "report.md").read_text()
    assert all(s in md for s in ("bm25", "vector", "hybrid", "ltr"))
    docs, queries, _, qrels = wands.load(str(data))
    assert len(docs) == 120 and len(queries) == 12 and sum(v == 2 for v in qrels["0"].values()) == 4
