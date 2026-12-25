#include "search/filter.h"

#include <algorithm>

#include "geo/geo.h"
#include "index/document.h"

namespace dc::search {

RoaringBitmap union_keys(const index::SegmentReader& seg, const std::vector<std::string>& keys) {
  std::vector<RoaringBitmap> parts;
  for (const auto& k : keys)
    if (auto ti = seg.filter_entry(k)) parts.push_back(seg.filter_bitmap(*ti));
  if (parts.empty()) return {};
  if (parts.size() == 1) return std::move(parts[0]);
  std::vector<const RoaringBitmap*> ptrs;
  for (auto& p : parts) ptrs.push_back(&p);
  return RoaringBitmap::or_many(ptrs);
}

bool delivers_to(const index::SegmentReader& seg, uint32_t doc, double lat, double lon) {
  size_t vertices = 0;
  const float* poly = seg.polygon(doc, &vertices);
  if (vertices >= 3) return geo::point_in_polygon(lat, lon, poly, vertices);
  const int f = seg.schema().numeric_field("delivery_radius_km");
  const float radius = f >= 0 ? seg.numeric(static_cast<uint32_t>(f), doc) : 0.0f;
  return geo::haversine_km(lat, lon, seg.lat(doc), seg.lon(doc)) <= (radius > 0 ? radius : index::kDefaultDeliveryKm);
}

RoaringBitmap FilterEngine::compute(const index::SegmentReader& seg, const FilterSpec& f) {
  const auto& schema = seg.schema();
  std::vector<RoaringBitmap> sets;

  for (const auto& [field, values] : f.terms) {
    std::vector<std::string> keys;
    for (const auto& v : values) keys.push_back(index::make_key(static_cast<uint8_t>(field), v));
    sets.push_back(union_keys(seg, keys));
    if (sets.back().empty()) return {};
  }

  bool radius_check = false;
  if (f.geo.mode == GeoFilter::Mode::kDelivery) {
    // Candidates only: materialize() tests the polygons. Covers are compacted, so a
    // restaurant delivering to the user may be keyed on any ancestor of their cell.
    uint64_t cell = geo::cell_of(f.geo.lat, f.geo.lon, schema.geo.cover_res);
    std::vector<std::string> keys;
    for (int r = 0; r <= schema.geo.cover_res && cell; ++r)
      keys.push_back(index::make_cell_key(index::kGeoCoverField, geo::parent_of(cell, r)));
    sets.push_back(union_keys(seg, keys));
    if (sets.back().empty()) return {};
  } else if (f.geo.mode == GeoFilter::Mode::kRadius) {
    const auto cells = geo::disk_cells(f.geo.lat, f.geo.lon, f.geo.radius_km, schema.geo.point_res);
    if (!cells.empty()) {  // otherwise the disk is too wide to list its cells: scan the documents
      std::vector<std::string> keys;
      for (uint64_t c : cells) keys.push_back(index::make_cell_key(index::kGeoPointField, c));
      sets.push_back(union_keys(seg, keys));
      if (sets.back().empty()) return {};
    }
    radius_check = true;
  }

  // Intersect smallest-first.
  std::sort(sets.begin(), sets.end(),
            [](const RoaringBitmap& a, const RoaringBitmap& b) { return a.cardinality() < b.cardinality(); });
  RoaringBitmap acc;
  bool have = false;
  for (auto& s : sets) {
    if (!have) {
      acc = std::move(s);
      have = true;
    } else {
      acc.and_inplace(s);
    }
    if (acc.empty()) return acc;
  }

  // Doc-value predicates.
  bool need_scan = radius_check || !f.ranges.empty() || f.open_slot >= 0;
  if (need_scan) {
    auto pass = [&](uint32_t d) {
      for (const auto& r : f.ranges) {
        float v = seg.numeric(static_cast<uint32_t>(r.field), d);
        if (v < r.lo || v > r.hi) return false;
      }
      if (f.open_slot >= 0 && !index::hours_open(seg.hours(d), f.open_slot)) return false;
      // Written so that a document without a location (NaN) fails.
      if (radius_check && !(geo::haversine_km(f.geo.lat, f.geo.lon, seg.lat(d), seg.lon(d)) <= f.geo.radius_km))
        return false;
      return true;
    };
    std::vector<uint32_t> keep;
    if (have) {
      acc.for_each([&](uint32_t d) {
        if (pass(d)) keep.push_back(d);
      });
    } else {
      for (uint32_t d = 0; d < seg.num_docs(); ++d)
        if (pass(d)) keep.push_back(d);
    }
    acc = RoaringBitmap::from_sorted(keep.data(), keep.size());
    have = true;
  }

  if (!have) acc = RoaringBitmap::from_range(0, seg.num_docs());
  for (const auto& [field, values] : f.exclude) {
    std::vector<std::string> keys;
    for (const auto& v : values) keys.push_back(index::make_key(static_cast<uint8_t>(field), v));
    acc.andnot_inplace(union_keys(seg, keys));
  }
  acc.run_optimize();
  return acc;
}

std::shared_ptr<const RoaringBitmap> FilterEngine::materialize(const index::SegmentReader& seg, const FilterSpec& f,
                                                               const std::string& cache_key, bool use_cache,
                                                               bool* cache_hit) {
  if (cache_hit) *cache_hit = false;
  if (f.empty()) return nullptr;
  std::string key = seg.uid() + "|" + cache_key;
  bool cacheable = use_cache && seg.on_disk();
  std::shared_ptr<const RoaringBitmap> bm = cacheable ? cache_.get(key) : nullptr;
  if (bm) {
    if (cache_hit) *cache_hit = true;
  } else {
    bm = std::make_shared<const RoaringBitmap>(compute(seg, f));
    if (cacheable) cache_.put(key, bm, bm->memory_bytes() + key.size() + 64);
  }
  if (f.geo.mode != GeoFilter::Mode::kDelivery || bm->empty()) return bm;
  std::vector<uint32_t> keep;
  bm->for_each([&](uint32_t d) {
    if (delivers_to(seg, d, f.geo.lat, f.geo.lon)) keep.push_back(d);
  });
  return std::make_shared<const RoaringBitmap>(RoaringBitmap::from_sorted(keep.data(), keep.size()));
}

}  // namespace dc::search
