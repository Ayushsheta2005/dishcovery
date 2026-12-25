#include "index/shard_index.h"

#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <iomanip>
#include <sstream>

#include "util/fs.h"
#include "util/log.h"
#include "util/timer.h"

namespace dc::index {

namespace {
constexpr const char* kCommitFile = "COMMIT";
constexpr const char* kWalFile = "wal.log";   // rotated logs are wal.<sequence>.log
constexpr const char* kLockFile = "LOCK";
}  // namespace

ShardIndex::ShardIndex(std::string dir, Schema schema, IndexOptions opt)
    : dir_(std::move(dir)), schema_(std::move(schema)), opt_(std::move(opt)) {
  policy_ = make_merge_policy(opt_.merge_policy);
  snapshot_ = std::make_shared<Snapshot>();
  // Caches compare generations, so a restarted shard must not reuse earlier ones.
  generation_.store(static_cast<uint64_t>(wall_ms()) << 10);
}

ShardIndex::~ShardIndex() {
  stop_background();
  if (!opt_.read_only) {
    try {
      bool has_ram = false;
      {
        std::lock_guard<std::mutex> lk(mu_);
        for (auto& e : segments_) has_ram |= e.ram || (!opt_.wal && e.deletes_dirty);
        has_ram |= !buffer_.empty();
      }
      if (has_ram) flush();
    } catch (const std::exception& e) {
      LOG_WARN("final flush failed: " << e.what());
    }
  }
  if (lock_fd_ >= 0) ::close(lock_fd_);
}

std::string ShardIndex::new_segment_uid() {
  std::ostringstream os;
  os << "seg_" << std::setw(8) << std::setfill('0') << next_uid_.fetch_add(1);
  return os.str();
}

SegmentWriteOptions ShardIndex::write_options(const std::string& uid, const std::string& source) const {
  SegmentWriteOptions o;
  o.uid = uid;
  o.codec = opt_.codec;
  o.build_hnsw = true;
  o.hnsw_min_docs = opt_.hnsw_min_docs;
  o.hnsw = opt_.hnsw;
  o.threads = opt_.build_threads;
  o.source = source;
  return o;
}

// ------------------------------------------------------------------ open / commit

void ShardIndex::open() {
  ensure_dir(dir_);
  std::lock_guard<std::mutex> lk(mu_);
  if (!opt_.read_only) lock_directory();
  std::set<std::string> live_files;
  std::string commit_path = join_path(dir_, kCommitFile);
  if (path_exists(commit_path)) {
    json c = json::parse(read_file(commit_path));
    DC_CHECK(c.value("schema_fp", 0ull) == schema_.fingerprint(), "index at " + dir_ + " uses a different schema");
    commit_gen_ = c.value("generation", 0ull);
    next_uid_.store(c.value("next_uid", 1ull));
    for (const auto& s : c.at("segments")) {
      SegEntry e;
      std::string uid = s.at("uid").get<std::string>();
      auto storage = std::make_shared<DirStorage>(join_path(dir_, uid), false);
      e.seg = SegmentReader::open(storage, schema_);
      e.del_file = s.value("del", std::string());
      if (!e.del_file.empty()) {
        std::string bytes = read_file(join_path(dir_, e.del_file));
        ByteReader r(reinterpret_cast<const uint8_t*>(bytes.data()), bytes.size());
        e.deletes = std::make_shared<RoaringBitmap>(RoaringBitmap::deserialize(r));
        live_files.insert(e.del_file);
      }
      live_files.insert(uid);
      segments_.push_back(std::move(e));
    }
  }
  // Garbage-collect files left behind by crashed flushes/merges. A reader must not:
  // they may belong to a writer that is about to commit them.
  for (const auto& f : opt_.read_only ? std::vector<std::string>{} : list_dir(dir_)) {
    bool is_seg = f.rfind("seg_", 0) == 0, is_del = f.rfind("del_", 0) == 0;
    if ((is_seg || is_del) && !live_files.count(f)) {
      LOG_WARN("removing unreferenced " << f);
      remove_all(join_path(dir_, f));
    }
  }
  if (!opt_.read_only && opt_.wal) {
    std::vector<std::string> rotated;  // zero-padded sequence numbers sort in write order
    for (const auto& f : list_dir(dir_))
      if (f.rfind("wal.", 0) == 0 && f.size() == 18 && f.substr(14) == ".log") rotated.push_back(f);
    for (const auto& f : rotated) {
      replay_wal(join_path(dir_, f));
      rotated_wals_.push_back(join_path(dir_, f));
      next_wal_seq_ = std::stoull(f.substr(4, 10)) + 1;
    }
    std::string current = join_path(dir_, kWalFile);
    uint64_t valid = path_exists(current) ? replay_wal(current).valid_bytes : 0;
    refresh_locked();
    wal_.open(current, valid);
  }
  publish_locked();
  LOG_INFO("opened shard index " << dir_ << ": " << segments_.size() << " segments, "
                                 << snapshot_->live_docs << " live docs");
  if (opt_.background && !opt_.read_only) {
    maint_thread_ = std::thread([this] { maintenance_loop(); });
    merge_thread_ = std::thread([this] { merge_loop(); });
  }
}

void ShardIndex::lock_directory() {
  std::string path = join_path(dir_, kLockFile);
  lock_fd_ = ::open(path.c_str(), O_RDWR | O_CREAT, 0644);
  if (lock_fd_ < 0) fail("cannot create " + path);
  if (::flock(lock_fd_, LOCK_EX | LOCK_NB) != 0) fail("index at " + dir_ + " is open for writing elsewhere");
}

Wal::Recovered ShardIndex::replay_wal(const std::string& path) {
  auto r = Wal::replay(path, [&](char op, std::string_view payload) {
    try {
      if (op == 'A') {
        buffer_locked(parse_document(json::parse(payload), schema_));
      } else if (op == 'D') {
        unbuffer_locked(std::string(payload));
        tombstone_locked(std::string(payload));
      }
    } catch (const std::exception& e) {
      LOG_ERROR("skipping a logged operation this build cannot apply (" << path << "): " << e.what());
    }
  });
  if (r.dropped_bytes) LOG_WARN("dropped " << r.dropped_bytes << " bytes of an incomplete record in " << path);
  wal_dropped_bytes_ += r.dropped_bytes;
  LOG_INFO("replayed " << r.records << " operations from " << path);
  return r;
}

void ShardIndex::rotate_wal_locked() {
  if (!wal_.is_open() || wal_.empty()) return;
  std::ostringstream os;
  os << "wal." << std::setw(10) << std::setfill('0') << next_wal_seq_++ << ".log";
  std::string archive = join_path(dir_, os.str());
  wal_.rotate(archive);
  rotated_wals_.push_back(archive);
}

void ShardIndex::drop_wals_locked(const std::vector<std::string>& paths) {
  for (const auto& p : paths) {
    std::remove(p.c_str());
    std::erase(rotated_wals_, p);
  }
}

void ShardIndex::commit() {
  std::lock_guard<std::mutex> lk(mu_);
  commit_locked();
}

void ShardIndex::commit_locked() {
  commit_pending_ = true;
  ++commit_gen_;
  std::vector<std::string> obsolete_dels;
  json segs = json::array();
  for (auto& e : segments_) {
    if (e.ram) continue;
    if (e.deletes_dirty) {
      std::string name = "del_" + e.seg->uid() + "_" + std::to_string(commit_gen_) + ".rbm";
      ByteWriter w;
      e.deletes->serialize(w);
      write_file_atomic(join_path(dir_, name),
                        std::string_view(reinterpret_cast<const char*>(w.data()), w.size()));
      if (!e.del_file.empty()) obsolete_dels.push_back(e.del_file);
      e.del_file = name;
      e.deletes_dirty = false;
    }
    json s = {{"uid", e.seg->uid()}, {"docs", e.seg->num_docs()}};
    if (!e.del_file.empty()) s["del"] = e.del_file;
    segs.push_back(s);
  }
  json c = {{"generation", commit_gen_},
            {"next_uid", next_uid_.load()},
            {"schema_fp", schema_.fingerprint()},
            {"segments", segs},
            {"committed_ms", wall_ms()}};
  write_file_atomic(join_path(dir_, kCommitFile), c.dump(2));
  commit_pending_ = false;
  for (auto& d : obsolete_dels) remove_all(join_path(dir_, d));
}

void ShardIndex::adopt_segment(const std::string& uid) {
  auto storage = std::make_shared<DirStorage>(join_path(dir_, uid), false);
  auto seg = SegmentReader::open(storage, schema_);
  sync_dir(join_path(dir_, uid));
  std::lock_guard<std::mutex> lk(mu_);
  SegEntry e;
  e.seg = seg;
  segments_.push_back(std::move(e));
  publish_locked();
}

// ------------------------------------------------------------------ writes

void ShardIndex::add(Document doc, const std::string& raw_json) {
  DC_CHECK(!opt_.read_only, "index is read-only");
  std::lock_guard<std::mutex> lk(mu_);
  if (opt_.wal) wal_.append('A', raw_json);
  buffer_locked(std::move(doc));
  docs_added_.fetch_add(1);
}

bool ShardIndex::remove(const std::string& id) {
  DC_CHECK(!opt_.read_only, "index is read-only");
  std::lock_guard<std::mutex> lk(mu_);
  if (opt_.wal) wal_.append('D', id);
  bool buffered = unbuffer_locked(id);
  bool searchable = tombstone_locked(id);
  if (searchable) publish_locked();
  if (buffered || searchable) docs_deleted_.fetch_add(1);
  return buffered || searchable;
}

void ShardIndex::sync() {
  if (opt_.wal && opt_.wal_sync && !opt_.read_only) wal_.sync();
}

// An older copy in a segment keeps serving until refresh_locked() replaces it.
void ShardIndex::buffer_locked(Document doc) {
  unbuffer_locked(doc.id);
  buffer_ids_[doc.id] = buffer_.size();
  buffer_.push_back(std::move(doc));
  buffer_live_.push_back(true);
  buffer_add_ns_.push_back(now_ns());
}

bool ShardIndex::unbuffer_locked(const std::string& id) {
  auto it = buffer_ids_.find(id);
  if (it == buffer_ids_.end()) return false;
  buffer_live_[it->second] = false;
  buffer_ids_.erase(it);
  return true;
}

bool ShardIndex::tombstone_locked(const std::string& id) {
  bool found = false;
  for (auto& e : segments_) {
    auto d = e.seg->find(id);
    if (!d || (e.deletes && e.deletes->contains(*d))) continue;
    auto nb = e.deletes ? std::make_shared<RoaringBitmap>(*e.deletes) : std::make_shared<RoaringBitmap>();
    nb->add(*d);
    e.deletes = std::move(nb);
    e.deletes_dirty = !e.ram;
    found = true;
  }
  return found;
}

void ShardIndex::refresh() {
  std::lock_guard<std::mutex> lk(mu_);
  refresh_locked();
}

void ShardIndex::refresh_locked() {
  if (buffer_.empty()) return;
  Stopwatch sw;
  SegmentBuilder b(schema_);
  std::vector<uint64_t> add_times;
  for (size_t i = 0; i < buffer_.size(); ++i) {
    if (!buffer_live_[i]) continue;
    b.add(buffer_[i]);
    add_times.push_back(buffer_add_ns_[i]);
  }
  auto clear_buffer = [&] {
    buffer_.clear();
    buffer_live_.clear();
    buffer_ids_.clear();
    buffer_add_ns_.clear();
  };
  if (b.num_docs() == 0) return clear_buffer();
  auto storage = std::make_shared<MemoryStorage>();
  auto wo = write_options(new_segment_uid(), "refresh");
  wo.build_hnsw = false;  // RAM segments are small: vector search scans them
  b.write(*storage, wo);
  SegEntry e;
  e.seg = SegmentReader::open(storage, schema_);
  e.ram = true;
  // Nothing above changed the index, so a failure leaves the buffer to retry.
  for (const auto& [id, _] : buffer_ids_) tombstone_locked(id);
  segments_.push_back(std::move(e));
  clear_buffer();
  publish_locked();
  uint64_t t = now_ns();
  for (uint64_t a : add_times) visibility_us_.record((t - a) / 1000);
  refresh_us_.record(sw.elapsed_us());
  refreshes_.fetch_add(1);
}

void ShardIndex::flush() {
  if (opt_.read_only) return;
  std::lock_guard<std::mutex> flk(flush_mu_);
  Stopwatch sw;
  std::vector<std::string> uids;
  std::vector<MergeSource> sources;
  std::vector<std::shared_ptr<const RoaringBitmap>> captured;
  std::vector<std::string> wals;  // exactly the log files whose writes this flush makes durable
  std::string uid;
  {
    std::lock_guard<std::mutex> lk(mu_);
    refresh_locked();
    for (auto& e : segments_) {
      if (!e.ram) continue;
      uids.push_back(e.seg->uid());
      sources.push_back({e.seg, e.deletes});
      captured.push_back(e.deletes);
    }
    rotate_wal_locked();
    wals = rotated_wals_;
    if (sources.empty()) {  // nothing but tombstones, if anything
      bool dirty = commit_pending_ || !wals.empty();
      for (auto& e : segments_) dirty |= e.deletes_dirty;
      if (dirty) commit_locked();
      drop_wals_locked(wals);
      return;
    }
    uid = new_segment_uid();
  }
  auto storage = std::make_shared<DirStorage>(join_path(dir_, uid), true);
  MergeResult res = merge_segments(sources, schema_, *storage, write_options(uid, "flush"));
  std::shared_ptr<SegmentReader> reader;
  if (res.meta.num_docs > 0) reader = SegmentReader::open(storage, schema_);
  else storage->destroy();
  {
    std::lock_guard<std::mutex> lk(mu_);
    install_merged_locked(uids, captured, res, reader);
    drop_wals_locked(wals);
  }
  bytes_flushed_.fetch_add(res.bytes_written);
  flushes_.fetch_add(1);
  flush_us_.record(sw.elapsed_us());
  {
    std::lock_guard<std::mutex> lk(wake_mu_);
    merge_wanted_ = true;
  }
  wake_cv_.notify_all();
}

void ShardIndex::install_merged_locked(const std::vector<std::string>& uids,
                                       const std::vector<std::shared_ptr<const RoaringBitmap>>& captured,
                                       const MergeResult& res, std::shared_ptr<SegmentReader> merged) {
  if (merged) sync_dir(join_path(dir_, merged->uid()));
  std::vector<uint32_t> carried;
  size_t insert_at = SIZE_MAX;
  for (size_t i = 0; i < uids.size(); ++i) {
    for (size_t k = 0; k < segments_.size(); ++k) {
      if (segments_[k].seg->uid() != uids[i]) continue;
      const auto& cur = segments_[k].deletes;
      if (cur && cur != captured[i]) {
        cur->for_each([&](uint32_t d) {
          if (captured[i] && captured[i]->contains(d)) return;
          int32_t nd = res.doc_maps[i][d];
          if (nd >= 0) carried.push_back(static_cast<uint32_t>(nd));
        });
      }
      insert_at = std::min(insert_at, k);
      break;
    }
  }
  std::vector<SegEntry> next;
  std::vector<std::shared_ptr<SegmentReader>> replaced;
  for (size_t k = 0; k < segments_.size(); ++k) {
    bool is_source = std::find(uids.begin(), uids.end(), segments_[k].seg->uid()) != uids.end();
    if (k == insert_at && merged) {
      SegEntry e;
      e.seg = merged;
      if (!carried.empty()) {
        std::sort(carried.begin(), carried.end());
        carried.erase(std::unique(carried.begin(), carried.end()), carried.end());
        e.deletes = std::make_shared<RoaringBitmap>(RoaringBitmap::from_sorted(carried.data(), carried.size()));
        e.deletes_dirty = true;
      }
      next.push_back(std::move(e));
    }
    if (is_source) {
      replaced.push_back(segments_[k].seg);
      continue;
    }
    next.push_back(std::move(segments_[k]));
  }
  segments_ = std::move(next);
  publish_locked();
  commit_locked();  // if this throws, the files the old commit names stay on disk
  for (auto& seg : replaced) seg->mark_obsolete();
}

void ShardIndex::publish_locked() {
  auto snap = std::make_shared<Snapshot>();
  snap->generation = generation_.fetch_add(1) + 1;
  for (auto& e : segments_) {
    snap->segments.push_back({e.seg, e.deletes});
    snap->max_docs += e.seg->num_docs();
    snap->live_docs += e.seg->num_docs() - (e.deletes ? e.deletes->cardinality() : 0);
  }
  std::lock_guard<std::mutex> lk(snap_mu_);
  snapshot_ = std::move(snap);
}

std::shared_ptr<const Snapshot> ShardIndex::snapshot() const {
  std::lock_guard<std::mutex> lk(snap_mu_);
  return snapshot_;
}

// ------------------------------------------------------------------ merges

std::vector<SegmentStat> ShardIndex::disk_stats_locked() const {
  std::vector<SegmentStat> out;
  for (auto& e : segments_) {
    if (e.ram) continue;
    out.push_back({e.seg->uid(), e.seg->size_bytes(), e.seg->num_docs(),
                   static_cast<uint32_t>(e.deletes ? e.deletes->cardinality() : 0)});
  }
  return out;
}

void ShardIndex::maybe_merge() {
  if (opt_.read_only) return;
  std::lock_guard<std::mutex> mlk(merge_mu_);
  std::vector<MergeSpec> specs;
  {
    std::lock_guard<std::mutex> lk(mu_);
    specs = policy_->find_merges(disk_stats_locked(), merging_);
    for (auto& s : specs)
      for (auto& u : s.uids) merging_.insert(u);
  }
  for (auto& s : specs) run_merge(s);
}

void ShardIndex::force_merge(int max_segments) {
  if (opt_.read_only) return;
  flush();
  std::lock_guard<std::mutex> mlk(merge_mu_);
  for (int round = 0; round < 64; ++round) {
    std::vector<MergeSpec> specs;
    {
      std::lock_guard<std::mutex> lk(mu_);
      specs = policy_->find_forced_merges(disk_stats_locked(), max_segments);
      for (auto& s : specs)
        for (auto& u : s.uids) merging_.insert(u);
    }
    if (specs.empty()) return;
    for (auto& s : specs) run_merge(s);
  }
}

void ShardIndex::run_merge(const MergeSpec& spec) {
  Stopwatch sw;
  std::vector<MergeSource> sources;
  std::vector<std::shared_ptr<const RoaringBitmap>> captured;
  std::string uid;
  {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto& u : spec.uids)
      for (auto& e : segments_)
        if (e.seg->uid() == u) {
          sources.push_back({e.seg, e.deletes});
          captured.push_back(e.deletes);
        }
    uid = new_segment_uid();
  }
  if (sources.size() != spec.uids.size()) {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto& u : spec.uids) merging_.erase(u);
    return;
  }
  try {
    auto storage = std::make_shared<DirStorage>(join_path(dir_, uid), true);
    MergeResult res = merge_segments(sources, schema_, *storage, write_options(uid, "merge"));
    std::shared_ptr<SegmentReader> reader;
    if (res.meta.num_docs > 0) reader = SegmentReader::open(storage, schema_);
    else storage->destroy();
    std::lock_guard<std::mutex> lk(mu_);
    install_merged_locked(spec.uids, captured, res, reader);
    for (auto& u : spec.uids) merging_.erase(u);
    bytes_merge_written_.fetch_add(res.bytes_written);
    bytes_merge_read_.fetch_add(res.bytes_read);
  } catch (...) {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto& u : spec.uids) merging_.erase(u);
    throw;
  }
  merges_.fetch_add(1);
  merge_us_.record(sw.elapsed_us());
}

// ------------------------------------------------------------------ background

void ShardIndex::maintenance_loop() {
  uint64_t last_flush = now_ns();
  while (!stop_.load()) {
    {
      std::unique_lock<std::mutex> lk(wake_mu_);
      wake_cv_.wait_for(lk, std::chrono::milliseconds(opt_.refresh_ms), [this] { return stop_.load(); });
    }
    if (stop_.load()) break;
    try {
      uint64_t ram_bytes = 0;
      {
        std::lock_guard<std::mutex> lk(mu_);
        refresh_locked();
        for (auto& e : segments_)
          if (e.ram) ram_bytes += e.seg->size_bytes();
      }
      if ((now_ns() - last_flush) / 1000000 >= opt_.flush_ms || ram_bytes > opt_.ram_max_bytes) {
        flush();
        last_flush = now_ns();
      }
    } catch (const std::exception& e) {
      LOG_ERROR("maintenance: " << e.what());
    }
  }
}

void ShardIndex::merge_loop() {
  while (!stop_.load()) {
    {
      std::unique_lock<std::mutex> lk(wake_mu_);
      wake_cv_.wait_for(lk, std::chrono::milliseconds(1000), [this] { return stop_.load() || merge_wanted_; });
      merge_wanted_ = false;
    }
    if (stop_.load()) break;
    try {
      maybe_merge();
    } catch (const std::exception& e) {
      LOG_ERROR("merge: " << e.what());
    }
  }
}

void ShardIndex::stop_background() {
  {
    std::lock_guard<std::mutex> lk(wake_mu_);
    stop_.store(true);
  }
  wake_cv_.notify_all();
  if (maint_thread_.joinable()) maint_thread_.join();
  if (merge_thread_.joinable()) merge_thread_.join();
}

json ShardIndex::stats() const {
  std::lock_guard<std::mutex> lk(mu_);
  json segs = json::array();
  uint64_t disk_bytes = 0, ram_bytes = 0, max_docs = 0, dels = 0;
  for (auto& e : segments_) {
    uint64_t d = e.deletes ? e.deletes->cardinality() : 0;
    segs.push_back({{"uid", e.seg->uid()},
                    {"docs", e.seg->num_docs()},
                    {"deleted", d},
                    {"bytes", e.seg->size_bytes()},
                    {"ram", e.ram},
                    {"hnsw", e.seg->meta().has_hnsw},
                    {"source", e.seg->meta().source}});
    (e.ram ? ram_bytes : disk_bytes) += e.seg->size_bytes();
    max_docs += e.seg->num_docs();
    dels += d;
  }
  return {{"dir", dir_},
          {"generation", generation_.load()},
          {"commit_generation", commit_gen_},
          {"segments", segs},
          {"num_segments", segments_.size()},
          {"max_docs", max_docs},
          {"live_docs", max_docs - dels},
          {"buffered_docs", buffer_.size()},
          {"wal_syncs", wal_.syncs()},
          {"wal_dropped_bytes", wal_dropped_bytes_},
          {"disk_bytes", disk_bytes},
          {"ram_bytes", ram_bytes},
          {"docs_added", docs_added_.load()},
          {"docs_deleted", docs_deleted_.load()},
          {"refreshes", refreshes_.load()},
          {"flushes", flushes_.load()},
          {"merges", merges_.load()},
          {"bytes_flushed", bytes_flushed_.load()},
          {"bytes_merge_written", bytes_merge_written_.load()},
          {"bytes_merge_read", bytes_merge_read_.load()},
          {"write_amplification",
           bytes_flushed_.load() ? static_cast<double>(bytes_flushed_.load() + bytes_merge_written_.load()) /
                                       static_cast<double>(bytes_flushed_.load())
                                 : 0.0},
          {"merge_policy", policy_->describe()},
          {"visibility_us", json::parse(visibility_us_.to_json())},
          {"refresh_us", json::parse(refresh_us_.to_json())},
          {"flush_us", json::parse(flush_us_.to_json())},
          {"merge_us", json::parse(merge_us_.to_json())}};
}

}  // namespace dc::index
