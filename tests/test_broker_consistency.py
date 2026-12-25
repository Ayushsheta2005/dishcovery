"""What the broker may cache, report and route to when shards change or fail."""
from __future__ import annotations

import asyncio
import random

import aiohttp
import pytest

from dishcovery.config import load_config
from dishcovery.serving.broker import Broker, SearchParams
from dishcovery.serving.shard_client import ClientOptions, ShardError, ShardGroup


class FakeGroup:
    """One shard whose /search and /features can be scripted."""

    def __init__(self, shard=0):
        self.shard_id = shard
        self.gen = 1
        self.name = "old"
        self.features_fail = 0
        self.on_search = None
        self.searches = 0

    @property
    def generation(self):
        return ((f"s{self.shard_id}r0", self.gen),)

    async def request(self, path, payload=None, method="POST", hedge=None, pin=None):
        if path == "/search":
            self.searches += 1
            body = {"generation": self.gen, "ctx": 1, "timings_us": {},
                    "paths": {p: {"hits": [[0, self.shard_id, 1.0]]} for p in payload["paths"]}}
            if self.on_search:
                self.on_search()
            return f"s{self.shard_id}r0", body, 1.0
        if self.features_fail:
            self.features_fail -= 1
            raise ShardError("replica died between the phases", 0)
        docs = payload["docs"]
        return pin, {"names": ["open_now"], "rows": [[1.0]] * len(docs),
                     "ids": [f"d{self.shard_id}"] * len(docs), "docs": [{"name": self.name}] * len(docs)}, 1.0

    async def broadcast(self, path, payload=None, method="POST"):
        return [("s0r0", None), ("s0r1", None)]


def make_broker(n=1):
    b = Broker(load_config("configs/smoke.yaml"), shard_urls=[["http://x"]] * n)
    b.groups = [FakeGroup(i) for i in range(n)]
    return b


def run(b, **kw):
    kw.setdefault("when", "tue 13:00")
    return asyncio.run(b.search(SearchParams(q="pizza", system="bm25", **kw)))


def test_result_computed_before_an_update_is_not_cached_as_current():
    b = make_broker()
    g = b.groups[0]

    def update_lands_mid_query():
        g.gen, g.name, g.on_search = 2, "new", None
    g.on_search = update_lands_mid_query
    g_features, g.name = g.name, "old"
    # The first query read generation 1; generation 2 arrived while it ran.
    original = g.request

    async def request(path, payload=None, **kw):
        name = "old" if path == "/features" and g.searches == 1 else g.name
        saved, g.name = g.name, name
        try:
            return await original(path, payload, **kw)
        finally:
            if path == "/features":
                g.name = saved
    g.request = request
    assert run(b)["results"][0]["name"] == "old"
    again = run(b)
    assert not again["cache_hit"] and again["results"][0]["name"] == "new"


def test_shard_lost_in_phase_two_is_reported_and_not_cached():
    b = make_broker(2)
    b.groups[1].features_fail = 99
    r = run(b)
    assert r["partial"]["failed_shards"] == [1]
    b.groups[1].features_fail = 0
    r = run(b)
    assert not r["cache_hit"] and len(r["results"]) == 2


def test_shard_that_fails_phase_two_once_is_retried():
    b = make_broker(2)
    b.groups[1].features_fail = 1
    r = run(b)
    assert len(r["results"]) == 2 and r["partial"]["failed_shards"] == []


def test_cache_separates_half_hours():
    b = make_broker()
    run(b, when="tue 21:00")
    assert not run(b, when="tue 21:30")["cache_hit"]  # a place closing at 21:30 must not look open


def test_write_that_no_replica_accepted_is_an_error():
    b = make_broker()
    with pytest.raises(ShardError):
        asyncio.run(b.index_docs([{"id": "d1", "restaurant_id": "r1", "embedding": [0.0]}]))
    with pytest.raises(ShardError):
        asyncio.run(b.delete_docs(["d1"]))


def group(opts=None):
    return ShardGroup(0, ["http://a", "http://b"], None, opts or ClientOptions())


def test_update_on_the_replica_with_the_lower_generation_is_noticed():
    """Replicas count generations independently, so one number per shard hides changes."""
    g = group()

    async def send(rep, method, path, payload):
        out = {"generation": gens[rep.name]}
        if hasattr(g, "_saw_generation"):
            g._saw_generation(rep, out)
        return rep, out, 1.0
    g._send = send
    gens = {"s0r0": 500, "s0r1": 480}
    asyncio.run(g.broadcast("/index"))
    before = g.generation
    gens = {"s0r0": 500, "s0r1": 481}      # an update that only r1 applied
    asyncio.run(g.broadcast("/index"))
    assert g.generation != before


def test_replica_recovers_after_one_slow_moment(monkeypatch):
    """One latency spike must not take a healthy replica out of rotation for good."""
    from dishcovery.serving import shard_client
    now = [1000.0]
    monkeypatch.setattr(shard_client.time, "monotonic", lambda: now[0])
    g = group()
    a, b = g.replicas
    a.ewma_ms, b.ewma_ms = 2000.0, 5.0     # a had one GC pause
    if hasattr(a, "updated_at"):
        a.updated_at = b.updated_at = now[0]
    random.seed(1)
    picks = 0
    for _ in range(600):                   # ten minutes, one request a second
        now[0] += 1.0
        r = g._pick()
        picks += r is a
        if hasattr(g, "_observe"):
            g._observe(r, 5.0)
        else:
            r.ewma_ms = 0.8 * r.ewma_ms + 0.2 * 5.0
    assert picks > 100


def test_losing_a_hedge_counts_against_the_slow_replica():
    async def go():
        async with aiohttp.ClientSession() as s:
            g = ShardGroup(0, ["http://a", "http://b"], s, ClientOptions(hedge_min_ms=5, hedge_budget=1.0))
            g.recent_ms.extend([5.0] * 50)
            slow, fast = g.replicas
            slow.ewma_ms, fast.ewma_ms = 1.0, 50.0

            class Resp:
                status = 200

                def __init__(self, delay):
                    self.delay = delay

                async def __aenter__(self):
                    await asyncio.sleep(self.delay)
                    return self

                async def __aexit__(self, *a):
                    pass

                async def read(self):
                    return b'{"generation": 1}'

            class Session:
                def request(self, method, url, **kw):
                    return Resp(0.5 if url.startswith("http://a") else 0.0)
            g.session = Session()
            name, _, _ = await g.request("/search", {})
            assert name == "s0r1"
            await asyncio.sleep(0)
            assert slow.ewma_ms > 1.0      # we waited for it and gave up; that is information
    asyncio.run(go())
