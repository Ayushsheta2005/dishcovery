# Dishcovery

Search and ranking for food delivery: a C++20 search engine with a Python query, ranking and serving layer.

A query such as "cheap vegan near me open now" has to be understood, limited to restaurants that deliver to the user
and are open, matched by words and by meaning, and then ranked. This project implements every one of those steps.

- **Index engine written from scratch in C++20:** analyzers, compressed postings with skip lists, Roaring bitmaps,
  immutable segments with background merges, HNSW vector search and an autocomplete FST.
- **Three ways to find candidates:** keyword (BM25), vector (HNSW) and location (H3 delivery zones), combined with
  reciprocal rank fusion (RRF).
- **Learned ranking:** LambdaMART over 46 features, then diversification and facets.
- **Sharded serving:** replicas, hedged requests, consistent two-phase reads, a result cache and near-real-time writes.
- **Measurement harness:** ranking evaluation on human judgements, significance tests, an ablation per component, an
  open-loop load generator and an Elasticsearch baseline.

## Status

| Part | State |
|---|---|
| Engine, query understanding, ranking, serving | Implemented, 118 C++ and 44 Python tests passing |
| Index size, vector recall, pruning, durable writes, latency under load | Measured on a laptop, see [Results](#results) |
| Ranking quality | Measured on a public product-search dataset with human judgements; **not measured on food** |
| Comparison with Elasticsearch | **Not run yet** |

## Results

**Ranking**, NDCG@10 on 479 real product searches from [WANDS](https://github.com/wayfair/WANDS) (furniture and home
goods), judged by people:

| Vector | BM25 | Hybrid | Hybrid + LambdaMART |
|---|---|---|---|
| 0.662 | 0.723 | 0.737 | **0.761** |

LambdaMART is cross-validated over queries; its gain over BM25 and over hybrid is significant (p < 0.001).

**Speed and size.** Measured on an Apple M5 laptop with 16 GB of memory, on 522,012 **synthetic** dishes and restaurants. Synthetic menus
repeat dishes and words more than real ones do, which flatters compression and the vector index.
[docs/RESULTS.md](docs/RESULTS.md) has the method and every table.

| | |
|---|---|
| Postings on disk, one shard of 259,503 documents | 6.4 MB with PForDelta, 15.3 MB with VByte, 54.4 MB raw |
| Vector search, recall@100 at `ef` 100 | 0.9985 at a mean of 0.15 ms (100,000 MiniLM vectors, one thread) |
| The same with a filter that keeps 10% of documents | 0.9973 at a mean of 0.29 ms |
| Engine under open-loop load: BM25, vector and location search on 2 shards | p50 6.2 ms, p99 38 ms at 400 queries per second; saturated at 800 |
| Whole system with ranking, one Python gateway process | p50 44 ms, p99 about 100 to 135 ms at 5 queries per second; the gateway is the limit from 10 to 20 up |
| MaxScore against scoring every match, top 10, median | 0.29 ms against 0.71 ms |
| New document searchable | p50 186 ms, p95 197 ms (refresh every 200 ms) |
| Durable writes (each acknowledged after the disk sync) | 292 per second with one writer, 1,342 with 32 writers sharing syncs |

## Architecture

### Life of a query

```mermaid
flowchart TB
    subgraph understand["1. Understand"]
        direction LR
        q["Query, location, time"] --> qu["Spelling, segments,<br/>intent, filters"]
    end
    subgraph retrieve["2. Retrieve: one replica of every shard"]
        direction LR
        s0["Shard 0"] ~~~ s1["Shard 1"] ~~~ sn["Shard N"]
    end
    subgraph rank["3. Rank"]
        direction LR
        rrf["RRF fusion"] --> feat["Fetch features<br/>from the same replicas"] --> ltr["LambdaMART"] --> out["Diversify,<br/>count facets"]
    end
    understand --> retrieve
    retrieve -->|top hits per path| rank
```

The broker, query understanding and ranking are Python (`dishcovery/`). Shards are C++ processes (`core/`) that speak
JSON over HTTP. The broker calls the shards twice: once to retrieve candidates, once to fetch ranking features for the
few that survive fusion. The second call goes to the replica that answered the first and names the snapshot it used, so
document numbers stay valid even if a merge finishes in between.

### Inside a shard

```mermaid
flowchart LR
    subgraph read["Read path"]
        direction TB
        f["Filter bitmap<br/>keywords, delivery zone, price, hours"]
        f --> bm["BM25 with MaxScore"]
        f --> hn["HNSW or exact scan"]
        f --> geo["Popularity and distance"]
    end
    subgraph write["Write path"]
        direction TB
        w["Document"] --> wal["Write-ahead log and buffer"]
        wal -->|every 200 ms| ram["RAM segment"]
        ram -->|flush| disk["Disk segment, memory-mapped"]
        disk --> merge["Background merge"]
    end
    write -->|snapshot| read
```

[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) walks through one query and one write in detail and lists the on-disk files.

## Quickstart

You need Python 3.9 or newer, CMake 3.20 or newer and a C++20 compiler. The build downloads H3, utf8proc,
nlohmann/json and cpp-httplib from GitHub.

```bash
git clone https://github.com/Ayushsheta2005/dishcovery && cd dishcovery
make venv build     # virtualenv in .venv, engine in build/
make test           # 118 C++ and 44 Python tests
make smoke          # synthetic data, index, 2 shards x 2 replicas, training, evaluation, benchmarks
```

`make smoke` takes several minutes, stops its cluster at the end and writes `work/smoke/results/RESULTS.md`. Start the
cluster again to try queries by hand:

```bash
.venv/bin/python -m dishcovery.cli --config configs/smoke.yaml cluster up
.venv/bin/python -m dishcovery.cli --config configs/smoke.yaml search "chickenbiryani" --time "fri 19:30"
.venv/bin/python -m dishcovery.cli --config configs/smoke.yaml qu "cheap vegan near me open now"
.venv/bin/python -m dishcovery.cli --config configs/smoke.yaml cluster down
```

While the cluster is up, the gateway serves a small search page at http://127.0.0.1:8090/.

## Tests

```bash
./build/core/dishcovery_tests    # C++ unit tests
.venv/bin/python -m pytest -q    # Python tests
make build-asan                  # C++ tests under AddressSanitizer and UBSan
make build-tsan                  # C++ tests under ThreadSanitizer
```

On Linux, run the first of these as `ASAN_OPTIONS=detect_leaks=0 make build-asan`: one test leaks an index on purpose to
simulate a crash, and the leak checker would report it.

The Porter2 stemmer is checked against 3,000 words stemmed by the reference Snowball implementation. CI builds the
engine, runs both test suites and then the smoke run.

## How it works

**Keyword search.** Postings are stored in blocks of 128 as raw integers, VByte or PForDelta, with a multi-level skip
list on top. Scoring is BM25 per field with field weights, and MaxScore skips documents that cannot reach the top k.
Positions sit in a separate file and are read only for phrase and proximity features.

**Filtering.** Diet, price, opening hours and delivery zone become one Roaring bitmap per segment, which is cached. The
bitmap takes part in the BM25 loop, so documents that cannot be delivered are never scored. The engine also has
"score first, filter later" modes, so the difference can be measured.

**Delivery zones.** Each restaurant has a polygon, indexed as a compacted set of H3 cells. "Who delivers to me?" looks
up the user's cell and its ancestors, at most 8 bitmaps, and an exact point-in-polygon test decides.

**Vector search.** One HNSW graph per segment, with filtered search. Identical vectors share one node: chains list the
same dish many times, and copies would otherwise link only to each other. When the filter leaves few documents, or the
segment is small, the engine scans the vectors exactly instead.

**Query understanding.** SymSpell spelling correction ("biriyani" becomes "biryani"), segmentation ("chickenbiryani"
becomes "chicken biryani"), attribute extraction ("cheap", "vegan", "open now"), entity linking, an intent classifier
and weighted synonyms such as brinjal, eggplant and baingan.

**Ranking.** 46 features cover text match, vector similarity, fusion ranks, rating and price, distance, time of day,
agreement with the parsed query, and click history. Training uses LightGBM. If it is missing, a NumPy LambdaMART takes
over; it computes the gradients itself and uses scikit-learn regression trees.

**Serving.** The broker picks a replica by power-of-two-choices on load and latency. If a shard has not answered by its
recent p95, a second replica gets the same request, for at most 5% of requests. If a whole shard fails, the answer
comes from the others and is marked partial.

### Own code and libraries

| Written here | Library |
|---|---|
| Analyzers, Porter2, codecs, skip lists, Roaring, segments, merges, FST, HNSW, BM25 and MaxScore | H3 (hexagon grid), utf8proc (Unicode), nlohmann/json, cpp-httplib |
| SymSpell, segmentation, entity linking, RRF, MMR, hedging, metrics and significance tests | LightGBM, scikit-learn, sentence-transformers, aiohttp |

## Full experiment

[docs/RUNBOOK.md](docs/RUNBOOK.md) has hardware sizes, timings and every command. In short:

```bash
bash scripts/setup.sh                                   # toolchain, full Python dependencies, build, tests
# put the Yelp Open Dataset JSON files in data/raw/yelp/
docker compose -f docker/docker-compose.yml up -d       # Elasticsearch 8.15
bash scripts/run_full.sh configs/yelp.yaml              # quality, latency and ablations, ~2M documents
bash scripts/run_full.sh configs/1m.yaml latency
bash scripts/run_full.sh configs/10m.yaml latency
```

Then grade the pooled results by hand (`dishcovery labels hand`) and run `dishcovery eval --labels hand`.

Two smaller runs fit on a laptop: `configs/laptop.yaml` (522,012 synthetic documents) and
`python -m dishcovery.experiments.wands --data data/raw/wands`, which ranks the public
[WANDS](https://github.com/wayfair/WANDS) product-search dataset with 5-fold cross-validation on its human judgements.

What the harness reports:

- **Quality:** NDCG@10, MRR and Recall@100 for exact match, BM25, BM25 with query understanding, hybrid, LambdaMART and
  two Elasticsearch setups (defaults, and the same parsed query the engine gets), with bootstrap confidence intervals
  and a paired randomization test.
- **Latency:** p50, p95 and p99 end to end and per stage, under open-loop load.
- **Ablations:** filter-aware against post-filtering, codecs, merge policies, HNSW recall against latency, hedging with
  a slow replica, result cache, and time until a new document is searchable.

The test set is [50 queries in 10 classes](data/eval/queries.jsonl), each with a place and a local time, graded 0 to 3
using [these guidelines](data/eval/LABELING_GUIDELINES.md). Automatically generated labels are used for training only;
any report computed from them is marked as diagnostic. [docs/EVALUATION.md](docs/EVALUATION.md) has the full method.

## Limitations

- **Few recorded results.** No ranking quality on food, no Elasticsearch comparison and nothing at 10M documents
  yet.
- **One gateway process is slow.** Query embedding and ranking run in Python; the engine handles far more than the
  gateway can send it.
- **Partly synthetic data, even with Yelp.** Yelp has no menus or delivery areas, so dishes, prices and delivery
  polygons are generated from the restaurant's categories, reviews and surroundings. The 10M corpus is the Yelp corpus
  cloned into shifted cities. Click history is simulated.
- **Small test set.** 50 queries, 5 per class, so per-class results would only be indicative.
- **Durable writes are slow.** A write is acknowledged only after its log record is on disk, about 3 ms on the laptop.
  Concurrent writers share a sync.
- **Replicas do not repair each other.** A replica that missed a write stays behind until it is rebuilt.
- **Scores use per-shard statistics.** Term rarity is counted within a shard, so scores differ slightly between shards.
- **No authentication.** Write and admin endpoints are open, so keep the cluster on a private network.
- **JSON between broker and shards** is simple but slow for the feature-fetch step. A binary protocol is the next step.

[docs/DESIGN.md](docs/DESIGN.md) explains each choice, its alternative and the measurement meant to settle it: document
or term partitioning, merge policy, codecs, hedging, caching and more.

## Repository layout

```
core/src/analysis     tokenizer, stopwords, Porter2, analyzers
core/src/codec        VByte, bit packing, PForDelta, Roaring
core/src/index        postings, segments, merger, merge policies, write path
core/src/search       filters, BM25 and MaxScore, exact, vector and geo retrieval, features
core/src/vector       HNSW and distance kernels
core/src/geo, fst     H3 covers; autocomplete transducer
core/src/server       shard HTTP server
core/bench, tests     micro-benchmarks and unit tests
dishcovery/data       Yelp and OSM loaders, synthetic generator, menus, delivery polygons
dishcovery/qu         query understanding
dishcovery/serving    broker, shard client, cache, gateway, cluster launcher
dishcovery/ranking    fusion, features, LambdaMART, diversification
dishcovery/labels     query set, training labels, click simulation, labelling tool
dishcovery/eval       metrics, significance tests, reports
dishcovery/baselines  Elasticsearch
dishcovery/bench      load generator and benchmark runners
configs, docs         experiment configurations and documentation
```

## License

MIT. The Yelp Open Dataset is not included; download it from Yelp under its own terms.
