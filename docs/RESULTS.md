# Measured results

**Machine:** Apple M5 laptop, 16 GB of memory, macOS, 25 December 2026. Other programs were running (load average about 8
to 10), so read the times as indicative.
**Corpus:** 522,012 synthetic documents (30,000 made-up businesses and their dishes) from `configs/laptop.yaml`, embedded
with all-MiniLM-L6-v2, 384 dimensions, in 2 shards. Synthetic menus repeat dishes and words, which flatters compression
and the vector index. Expect smaller gains on real data.

## Ranking quality

On [WANDS](https://github.com/wayfair/WANDS), not on food: 42,994 Wayfair products, 480 real queries and 233,448
judgements made by people. One query has no relevant product and is left out. All methods search the same index, built
with all-MiniLM-L6-v2 embeddings. ± is half of a 95% bootstrap interval over queries.

| Method | NDCG@10 | MRR | Recall@100 | Top 10 judged |
|---|---|---|---|---|
| Vector | 0.662 ± 0.028 | 0.636 | 0.581 | 81% |
| BM25, weighted fields | 0.723 ± 0.027 | 0.691 | 0.634 | 91% |
| Hybrid: both, fused by rank | 0.737 ± 0.025 | 0.709 | 0.651 | 90% |
| Hybrid + LambdaMART | **0.761 ± 0.025** | 0.739 | 0.674 | 92% |

- LambdaMART beats BM25 by 0.038 (95% interval 0.025 to 0.051) and hybrid by 0.024 (0.015 to 0.033), both p < 0.001 in a
  paired randomization test. Hybrid beats BM25 by only 0.014 (p = 0.03, corrected for three comparisons).
- LambdaMART is the NumPy version with fixed settings, scored by 5-fold cross-validation over queries. Two other splits
  gave 0.764 and 0.766.
- Control: trained on judgements shuffled within each query, it drops to 0.653, so the gain comes from the judgements.
- Products nobody judged count as irrelevant, which hurts vector search most. Skipping them instead gives 0.758, 0.765,
  0.786 and 0.802, in the order of the table.
- Query understanding, delivery areas and opening hours play no part here, and Elasticsearch was not run.

## Index size

One shard, 259,503 documents, merged to one segment and built once per codec.

| Codec | Postings file | Against raw |
|---|---|---|
| raw 32-bit | 54.4 MB | 1.0x |
| VByte | 15.3 MB | 3.6x |
| PForDelta (default) | 6.4 MB | 8.5x |

Document ids alone, in one segment of 194,006 documents and 4,978,538 postings:

| Codec | Bits per posting | Decode, million ids per second |
|---|---|---|
| raw 32-bit | 32.0 | 1,357 |
| VByte | 9.33 | 711 |
| PForDelta | 6.38 | 1,094 |
| Roaring | 10.60 | 875 |

## Vector search

First 100,000 dish and restaurant vectors, 500 held-out queries, k = 100, M = 16, one search thread, exact brute force
as the truth. "Before" is the graph with one node per document; "after" has one node per distinct vector.

| `ef` | Recall before | Recall after | Mean before | Mean after |
|---|---|---|---|---|
| 100 | 0.9104 | 0.9985 | 0.10 ms | 0.15 ms |
| 200 | 0.9194 | 0.9991 | 0.17 ms | 0.24 ms |
| 400 | 0.9196 | 0.9991 | 0.27 ms | 0.48 ms |

| `ef`, with a filter keeping 10% | Recall before | Recall after | Mean before | Mean after |
|---|---|---|---|---|
| 100 | 0.8717 | 0.9973 | 0.47 ms | 0.29 ms |
| 200 | 0.8806 | 0.9988 | 0.83 ms | 0.47 ms |
| 400 | 0.8825 | 0.9993 | 1.73 ms | 0.84 ms |

Building with 6 threads went from 4.9 s to 0.9 s, and the graph from 14.1 MB to 3.2 MB (vectors excluded). Exact search
over the same vectors takes 5.1 ms.

Before the change, a larger `ef` could not help: copies of one dish filled each other's neighbour lists and cut off the
rest of the graph.

Inside the engine, where each shard has two segments with a graph each, recall@100 is 0.988 at `ef` 100 and 0.998 at
`ef` 400.

## Skipping work in keyword search

One shard, one thread, no caches. MaxScore returns the same results as scoring every match; tests check this.

| k | MaxScore p50 | Every match p50 | Documents scored, MaxScore | Every match |
|---|---|---|---|---|
| 10 | 0.29 ms | 0.71 ms | 5,258 | 23,807 |
| 100 | 0.52 ms | 0.84 ms | 7,914 | 23,807 |
| 1000 | 1.00 ms | 1.13 ms | 14,854 | 23,807 |

With the query's filters (delivery area, diet, price, hours), time for filter and scoring together:

| Mode | p50 | p99 | Documents scored |
|---|---|---|---|
| Filter inside the scoring loop (default) | 0.44 ms | 3.28 ms | 189 |
| Score every match, then filter | 1.16 ms | 6.64 ms | 25,587 |
| MaxScore, filter late | 1.13 ms | 7.18 ms | 24,726 |
| Take the top 10 x k, then filter | 1.28 ms | 9.95 ms | 15,867 |

The last one also misses most of the answer: it finds 15% of the true top 100.

## Engine under load

Open-loop arrivals for 30 seconds per rate, sent straight to one replica of each of the 2 shards. A request is the first
phase of a hybrid query (BM25, filtered vector and location search, filters not cached) and ends when the slower shard
answers. Client and shards share the laptop. Latency counts from the planned send time, in buckets about 15% wide.

| Queries per second | Achieved | p50 | p95 | p99 |
|---|---|---|---|---|
| 50 | 49.8 | 7.2 ms | 14.4 ms | 14.4 ms |
| 100 | 98.3 | 4.7 ms | 14.4 ms | 14.4 ms |
| 200 | 198.7 | 4.7 ms | 14.4 ms | 25.2 ms |
| 400 | 401.0 | 6.2 ms | 16.6 ms | 38.3 ms |
| 800 | 521.8 | saturated | saturated | saturated |

This leaves out query understanding, embedding the query, the feature phase and ranking, so it is not the latency a user
would see.

## Whole system under load

The same open-loop arrivals, 20 seconds per rate, through one Python gateway process: query understanding, MiniLM on the
CPU, both shard phases, LambdaMART (the NumPy version, not LightGBM) and diversification, with every cache bypassed.
**Rough numbers:** unrelated programs used 2 to 3 cores in run A and most of the processor in run B.

| Queries per second | Run A p50 / p99 | Run B p50 / p99 |
|---|---|---|
| 5 | 44 ms / 102 ms | 44 ms / 135 ms |
| 10 | 58 ms / 412 ms | 89 ms / 2.2 s |
| 20 | 135 ms / 627 ms | 58 ms / 2.5 s |
| 40 | 1.7 s / 3.4 s | 51 ms / timeouts, 10 failed requests |

The gateway is the bottleneck, not the engine. In run A at 40 queries per second the median time inside a shard was
1.8 ms, while the gateway waited 721 ms for the answer: its single event loop was busy. Embedding the query (about 8 ms)
runs on that loop. More gateway processes (`gateway_workers`, Linux) or a separate embedding service are the next step;
neither has been measured. An earlier run, on a laptop that was swapping, timed out from 10 queries per second.

## Time until a write is searchable

Visible on all replicas after 186 ms at the median, 197 ms at p95 and 261 ms at worst, with a refresh every 200 ms.

## Cost of durable writes

One document per write, no embeddings, 3 seconds per run, median of 3 runs. "Synced" waits for `F_FULLFSYNC`, the macOS
call that flushes the drive's own cache.

| Writers | No log | Log, not synced | Log, synced | Median wait, synced |
|---|---|---|---|---|
| 1 | 7,906/s | 5,507/s | 292/s | 3.0 ms |
| 8 | 7,374/s | 7,696/s | 1,075/s | 6.1 ms |
| 32 | 8,369/s | 7,348/s | 1,342/s | 21.2 ms |

Writers that arrive during a sync share the next one, which is why 32 writers get more than four times the throughput of
one.

## Not measured

- Hedging and the result cache on an undisturbed machine, and whole-system latency with several gateway processes.
- Ranking quality on food: the 50 food queries have not been graded by hand.
- Anything on real Yelp data, at 10M documents, or against Elasticsearch.

## Reproducing

```bash
C=configs/laptop.yaml
.venv/bin/python -m dishcovery.cli --config $C build
.venv/bin/python -m dishcovery.cli --config $C bench codecs    # also: pruning, filter, hnsw, nrt, engine, load
build/core/bench_hnsw --vectors work/laptop/corpus/embeddings.f32 --n 100000 --dim 384 --queries 500 --k 100 \
    --ef 100,200,400 --threads 6 --selectivity 0.1
.venv/bin/python -m dishcovery.experiments.wands --data data/raw/wands    # see EVALUATION.md for the files
build/core/bench_ingest --docs work/laptop/corpus/docs.jsonl --schema configs/schema.json --seconds 3
```
