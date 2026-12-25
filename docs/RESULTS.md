# Measured results

**Machine:** Apple M5 laptop, 16 GB of memory, macOS, 25 December 2026. Other programs were running (load average about 8
to 10), so read the times as indicative.
**Corpus:** 522,012 synthetic documents (30,000 made-up businesses and their dishes) from `configs/laptop.yaml`, embedded
with all-MiniLM-L6-v2, 384 dimensions, in 2 shards. Synthetic menus repeat dishes and words, which flatters compression
and the vector index. Expect smaller gains on real data.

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

- Latency under load, hedging, the result cache and time until a write is searchable, at this corpus size.
- Ranking quality. The evaluation on the public WANDS judgements is written (`dishcovery/experiments/wands.py`) but has
  not been run, and the 50 food queries have not been graded by hand.
- Anything on real Yelp data, at 10M documents, or against Elasticsearch.

## Reproducing

```bash
C=configs/laptop.yaml
.venv/bin/python -m dishcovery.cli --config $C build
.venv/bin/python -m dishcovery.cli --config $C bench codecs
build/core/bench_hnsw --vectors work/laptop/corpus/embeddings.f32 --n 100000 --dim 384 --queries 500 --k 100 \
    --ef 100,200,400 --threads 6 --selectivity 0.1
build/core/bench_ingest --docs work/laptop/corpus/docs.jsonl --schema configs/schema.json --seconds 3
```
