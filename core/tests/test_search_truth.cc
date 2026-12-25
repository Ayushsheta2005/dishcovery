// Search results compared with brute force over random corpora: BM25 pruning,
// filters, delivery zones and radius queries.
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <functional>
#include <map>
#include <random>
#include <set>

#include "analysis/analyzer.h"
#include "geo/geo.h"
#include "index/shard_index.h"
#include "search/searcher.h"
#include "testing.h"

using namespace dc;
using namespace dc::index;
using namespace dc::search;
namespace fs = std::filesystem;

namespace {

using Addr = std::pair<uint32_t, DocId>;

struct Corpus {
  std::string dir;
  std::unique_ptr<ShardIndex> idx;
  std::shared_ptr<const Snapshot> snap;
  std::map<std::string, json> docs;  // live documents
  Corpus() = default;
  Corpus(Corpus&&) = default;
  Corpus& operator=(Corpus&&) = default;
  ~Corpus() {
    snap.reset();
    idx.reset();
    if (!dir.empty()) fs::remove_all(dir);
  }
};

// `segments` flushed segments around (lat, lon), with updates and deletes.
Corpus make_corpus(uint32_t seed, int segments, int per_segment, double lat, double lon, double spread_deg,
                   int vocabulary = 40) {
  std::mt19937 rng(seed);
  Corpus c;
  auto p = fs::temp_directory_path() /
           ("dctruth_" + std::to_string(seed) + "_" + std::to_string(int(lat)) + "_" + std::to_string(::getpid()));
  fs::remove_all(p);
  c.dir = p.string();
  Schema schema = Schema::default_schema();
  schema.vector_dim = 4;
  IndexOptions o;
  o.background = false;
  o.hnsw_min_docs = 1u << 30;
  c.idx = std::make_unique<ShardIndex>(c.dir, schema, o);
  c.idx->open();
  auto unit = [&] { return std::uniform_real_distribution<double>(-1, 1)(rng); };
  auto text = [&](int n) {
    std::string s;
    for (int i = 0; i < n; ++i) {
      double u = std::uniform_real_distribution<double>(0, 1)(rng);
      s += "w" + std::to_string(int(vocabulary * u * u * u)) + " ";  // skewed term frequencies
    }
    return s;
  };
  for (int s = 0; s < segments; ++s) {
    for (int i = 0; i < per_segment; ++i) {
      std::string id = "d" + std::to_string(rng() % 10 == 0 ? rng() % (s * per_segment + i + 1) : s * per_segment + i);
      double la = lat + unit() * spread_deg, lo = lon + unit() * spread_deg / std::cos(lat * M_PI / 180);
      double km = 0.4 + 4.0 * std::abs(unit());
      json poly = json::array();
      int nv = 5 + rng() % 8;
      for (int v = 0; v < nv; ++v) {
        double t = 2 * M_PI * v / nv, r = km * (0.7 + 0.5 * std::abs(unit())) / 111.32;
        poly.push_back({la + r * std::sin(t), lo + r * std::cos(t) / std::cos(la * M_PI / 180)});
      }
      json d = {{"id", id}, {"type", "dish"}, {"restaurant_id", "r"}, {"name", text(1 + rng() % 4)},
                {"restaurant_name", text(2)}, {"cuisines", {rng() % 2 ? "indian" : "italian"}},
                {"description", text(3 + rng() % 25)}, {"diet", {rng() % 4 ? "non_veg" : "veg"}},
                {"price_tier", 1 + rng() % 4}, {"rating", 3.0}, {"popularity", 0.5}, {"lat", la}, {"lon", lo},
                {"delivery_polygon", poly}, {"embedding", {1.0f, 0.0f, 0.0f, 0.0f}}};
      c.idx->add(parse_document(d, schema), d.dump());
      c.docs[id] = d;
    }
    if (s + 1 < segments) c.idx->flush();  // the last segment stays in RAM
    else c.idx->refresh();
  }
  for (int i = 0; i < segments * per_segment / 12; ++i) {
    std::string id = "d" + std::to_string(rng() % (segments * per_segment));
    c.idx->remove(id);
    c.docs.erase(id);
  }
  c.snap = c.idx->snapshot();
  return c;
}

SearchRequest query(const Schema& s, std::mt19937& rng, int words) {
  SearchRequest r;
  for (int i = 0; i < words; ++i)
    r.terms.push_back({"w" + std::to_string(rng() % 40), 0.2f + (rng() % 10) / 10.0f, i, true});
  for (auto& f : s.text_fields) r.field_weights.push_back(f.weight);
  return r;
}

// Scores every live document that contains a query term.
std::map<Addr, double> exhaustive(Searcher& s, const Schema& schema, const Snapshot& snap, const SearchRequest& req,
                                 const std::function<bool(const SegmentReader&, DocId)>& admit) {
  std::map<Addr, double> out;
  const double k1 = schema.bm25.k1, b = schema.bm25.b;
  for (auto& c : s.compile(snap, req.terms, req.field_weights, true, false))
    for (uint32_t si = 0; si < snap.segments.size(); ++si) {
      auto& sv = snap.segments[si];
      auto ti = sv.seg->term(c.field, c.term);
      if (!ti) continue;
      auto it = sv.seg->postings(*ti);
      for (DocId d = it.next(); d != kNoMoreDocs; d = it.next()) {
        if (sv.is_deleted(d) || !admit(*sv.seg, d)) continue;
        double tf = it.freq(), dl = sv.seg->norm(c.field, d);
        out[{si, d}] += c.weight * c.idf * (k1 + 1) * tf / (tf + k1 * (1 - b + b * dl / c.avgdl));
      }
    }
  return out;
}

std::set<std::string> ids_of(const Snapshot& snap, const PathResult& r) {
  std::set<std::string> out;
  for (auto& h : r.hits)
    out.insert(json::parse(snap.segments[h.seg].seg->stored(h.doc)).at("id").get<std::string>());
  return out;
}

std::string diff(const std::set<std::string>& got, const std::set<std::string>& want) {
  int extra = 0, missing = 0;
  for (auto& x : got) extra += !want.count(x);
  for (auto& x : want) missing += !got.count(x);
  return std::to_string(extra) + " wrong and " + std::to_string(missing) + " missing of " + std::to_string(want.size());
}

}  // namespace

TEST(SearchTruth, PrunedTopKEqualsExhaustive) {
  for (uint32_t seed = 1; seed <= 6; ++seed) {
    auto c = make_corpus(seed, 1 + seed % 4, 900, 39.95, -75.16, 0.05);
    const Schema& schema = c.idx->schema();
    SearcherOptions so;
    so.postings_cache_min_df = seed % 2 ? 1 : 4096;  // cached and streamed cursors
    Searcher s(schema, so);
    std::mt19937 rng(seed);
    for (int q = 0; q < 60; ++q) {
      auto req = query(schema, rng, 1 + rng() % 7);
      req.bm25_k = std::vector<uint32_t>{1, 5, 20, 100, 5000}[rng() % 5];
      bool filtered = rng() % 2;
      int tier = schema.numeric_field("price_tier");
      float hi = 1 + rng() % 4;
      if (filtered) req.filter.ranges.push_back({tier, -INFINITY, hi});
      req.filter_mode = rng() % 2 ? FilterMode::kFilterAware : FilterMode::kPostFilter;
      auto want = exhaustive(s, schema, *c.snap, req, [&](const SegmentReader& g, DocId d) {
        return !filtered || g.numeric(tier, d) <= hi;
      });
      std::vector<double> scores;
      for (auto& [k, v] : want) scores.push_back(v);
      std::sort(scores.rbegin(), scores.rend());
      auto got = s.search(*c.snap, req);
      ASSERT_EQ(got.bm25.hits.size(), std::min<size_t>(req.bm25_k, scores.size()));
      for (size_t i = 0; i < got.bm25.hits.size(); ++i) {
        auto& h = got.bm25.hits[i];
        EXPECT_NEAR(h.score, scores[i], 1e-3);
        ASSERT_TRUE(want.count({h.seg, h.doc}));
        EXPECT_NEAR(want[Addr(h.seg, h.doc)], h.score, 1e-3);
      }
    }
  }
}

// "Who delivers to me" must agree with the polygon, not with the hexagons that approximate it.
TEST(SearchTruth, DeliveryFilterEqualsPolygonTest) {
  auto c = make_corpus(21, 3, 700, 39.95, -75.16, 0.06);
  Searcher s(c.idx->schema(), {});
  std::mt19937 rng(3);
  std::uniform_real_distribution<double> u(-0.05, 0.05);
  int bad = 0;
  std::string first;
  for (int q = 0; q < 60; ++q) {
    SearchRequest req;
    req.bm25 = false;
    req.geo = true;
    req.geo_k = 100000;
    req.filter.geo = {GeoFilter::Mode::kDelivery, 39.95 + u(rng), -75.16 + u(rng), 0};
    std::set<std::string> want;
    for (auto& [id, d] : c.docs) {
      std::vector<float> poly;
      for (auto& v : d["delivery_polygon"]) {
        poly.push_back(v[0].get<float>());
        poly.push_back(v[1].get<float>());
      }
      if (geo::point_in_polygon(req.filter.geo.lat, req.filter.geo.lon, poly.data(), poly.size() / 2)) want.insert(id);
    }
    auto got = ids_of(*c.snap, s.search(*c.snap, req).geo);
    if (got != want && ++bad == 1) first = diff(got, want);
  }
  if (bad) dctest::report_failure(__FILE__, __LINE__, std::to_string(bad) + " of 60 locations differ; first: " + first);
}

// Hexagon size varies across the globe, so the cells covering a disk must be
// computed for the place and not from the world average.
TEST(SearchTruth, RadiusFilterEqualsDistanceTest) {
  int n = 0;
  for (auto [lat, lon] : std::vector<std::pair<double, double>>{
           {39.95, -75.16}, {-33.87, 151.21}, {1.35, 103.82}, {60.17, 24.94}, {19.08, 72.88}, {48.0, -7.3}}) {
    auto c = make_corpus(40 + n++, 2, 1200, lat, lon, 0.12);
    Searcher s(c.idx->schema(), {});
    std::mt19937 rng(n);
    std::uniform_real_distribution<double> u(-0.08, 0.08);
    int bad = 0;
    std::string first;
    for (int q = 0; q < 60; ++q) {
      SearchRequest req;
      req.bm25 = false;
      req.geo = true;
      req.geo_k = 100000;
      double km = std::vector<double>{0.3, 1.0, 3.0, 8.0}[q % 4];
      req.filter.geo = {GeoFilter::Mode::kRadius, lat + u(rng), lon + u(rng), km};
      std::set<std::string> want;
      for (auto& [id, d] : c.docs)
        if (geo::haversine_km(req.filter.geo.lat, req.filter.geo.lon, float(d["lat"]), float(d["lon"])) <= km)
          want.insert(id);
      auto got = ids_of(*c.snap, s.search(*c.snap, req).geo);
      if (got != want && ++bad == 1) first = diff(got, want) + " at radius " + std::to_string(km);
    }
    if (bad)
      dctest::report_failure(__FILE__, __LINE__,
                             std::to_string(bad) + " of 60 queries wrong near " + std::to_string(lat) + "," +
                                 std::to_string(lon) + "; first: " + first);
  }
}

// Two different filters must never share a cache entry.
TEST(SearchTruth, CachedFilterIsNotReusedForANearbyUser) {
  auto c = make_corpus(61, 2, 3000, 33.45, -112.07, 0.004);  // Phoenix, dense
  Searcher s(c.idx->schema(), {});
  SearchRequest req;
  req.bm25 = false;
  req.geo = true;
  req.geo_k = 100000;
  auto near = [&](double lat, double lon) {
    std::set<std::string> want;
    for (auto& [id, d] : c.docs)
      if (geo::haversine_km(lat, lon, float(d["lat"]), float(d["lon"])) <= 0.1) want.insert(id);
    return want;
  };
  req.filter.geo = {GeoFilter::Mode::kRadius, 33.45001, -112.07004, 0.1};
  EXPECT_EQ(diff(ids_of(*c.snap, s.search(*c.snap, req).geo), near(33.45001, -112.07004)).substr(0, 21),
            std::string("0 wrong and 0 missing"));
  req.filter.geo = {GeoFilter::Mode::kRadius, 33.45004, -112.06996, 0.1};
  EXPECT_EQ(diff(ids_of(*c.snap, s.search(*c.snap, req).geo), near(33.45004, -112.06996)).substr(0, 21),
            std::string("0 wrong and 0 missing"));

  const auto& schema = c.idx->schema();
  FilterSpec one, two;
  one.terms.push_back({schema.keyword_field("diet"), {"veg,vegan"}});
  two.terms.push_back({schema.keyword_field("diet"), {"veg", "vegan"}});
  EXPECT_NE(one.cache_key(schema), two.cache_key(schema));
}

// Ten miles and more, which "within 10 miles" reaches: a ring of hexagons is not a
// circle, and the shortfall of its flat sides grows with the radius.
TEST(SearchTruth, WideRadiusFilterMissesNothing) {
  int n = 0;
  for (auto [lat, lon] :
       std::vector<std::pair<double, double>>{{6.5, 3.4}, {47.6, -122.3}, {51.5, -0.1}, {-33.87, 151.21}}) {
    auto c = make_corpus(80 + n++, 1, 6000, lat, lon, 0.6);
    Searcher s(c.idx->schema(), {});
    for (double km : {16.1, 40.0, 700.0}) {
      SearchRequest req;
      req.bm25 = false;
      req.geo = true;
      req.geo_k = 100000;
      req.filter.geo = {GeoFilter::Mode::kRadius, lat, lon, km};
      std::set<std::string> want;
      for (auto& [id, d] : c.docs)
        if (geo::haversine_km(lat, lon, float(d["lat"]), float(d["lon"])) <= km) want.insert(id);
      auto got = ids_of(*c.snap, s.search(*c.snap, req).geo);
      if (got != want)
        dctest::report_failure(__FILE__, __LINE__, diff(got, want) + " at " + std::to_string(lat) + ", " + std::to_string(km) + " km");
    }
  }
}
