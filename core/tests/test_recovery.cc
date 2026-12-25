// Durability, visibility and concurrency of the shard index: what a reader or a
// restarted process may observe while flushes, merges and crashes happen.
// A "crash" is a copy of the index directory taken while the index is open.
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <thread>

#include "index/shard_index.h"
#include "testing.h"

using namespace dc;
using namespace dc::index;
namespace fs = std::filesystem;

namespace {

std::string fresh_dir(const std::string& name) {
  auto p = fs::temp_directory_path() / ("dcrec_" + name + "_" + std::to_string(::getpid()));
  fs::remove_all(p);
  fs::create_directories(p);
  return p.string();
}

Schema test_schema() {
  Schema s = Schema::default_schema();
  s.vector_dim = 4;
  return s;
}

IndexOptions manual() {
  IndexOptions o;
  o.background = false;
  o.hnsw_min_docs = 1u << 30;
  return o;
}

json doc(const std::string& id, int version) {
  return json{{"id", id},           {"type", "dish"},      {"restaurant_id", "r1"},
              {"name", "dish v" + std::to_string(version)}, {"restaurant_name", "Place"},
              {"lat", 39.95},       {"lon", -75.16},       {"rating", 1.0 + version % 4},
              {"popularity", 0.5},  {"version", version},  {"embedding", {1.0f, 0.0f, 0.0f, 0.0f}}};
}

void put(ShardIndex& idx, const std::string& id, int version) {
  json j = doc(id, version);
  idx.add(parse_document(j, idx.schema()), j.dump());
}

// Name of the live copy of `id`, "" if absent, "DUPLICATE" if there are two.
std::string live_name(const Snapshot& s, const std::string& id) {
  std::string out;
  for (auto& sv : s.segments) {
    auto d = sv.seg->find(id);
    if (!d || sv.is_deleted(*d)) continue;
    if (!out.empty()) return "DUPLICATE";
    out = json::parse(sv.seg->stored(*d)).value("name", "?");
  }
  return out;
}

std::string crash_copy(const std::string& dir, const std::string& name) {
  std::string to = fresh_dir(name);
  fs::remove_all(to);
  // A flush may be renaming files while we copy; the copy is retried until consistent.
  for (int i = 0; i < 50; ++i) {
    std::error_code ec;
    fs::remove_all(to, ec);
    fs::copy(dir, to, fs::copy_options::recursive, ec);
    if (!ec) return to;
  }
  return to;
}

}  // namespace

// Any commit that runs while a flush is still writing its segment (a background
// merge does this) must not delete the log that flush depends on.
TEST(Recovery, CommitDuringFlushKeepsTheLog) {
  const int n = 6000;
  std::string dir = fresh_dir("d1");
  bool raced = false;
  for (int attempt = 0; attempt < 5 && !raced; ++attempt) {
    fs::remove_all(dir);
    ShardIndex idx(dir, test_schema(), manual());
    idx.open();
    for (int i = 0; i < n; ++i) put(idx, "d" + std::to_string(i), 1);
    idx.refresh();
    std::atomic<bool> done{false};
    std::thread flusher([&] {
      idx.flush();
      done = true;
    });
    auto rotated = [&] {
      for (auto& e : fs::directory_iterator(dir)) {
        auto f = e.path().filename().string();
        if (f.rfind("wal.", 0) == 0 && f != "wal.log") return true;
      }
      return false;
    };
    while (!done && !rotated()) std::this_thread::yield();
    idx.commit();
    raced = !done;  // the commit landed inside the flush
    if (raced) {
      std::string copy = crash_copy(dir, "d1_crash");
      ShardIndex again(copy, test_schema(), manual());
      again.open();
      EXPECT_EQ(again.snapshot()->live_docs, uint64_t(n));
    }
    flusher.join();
  }
  EXPECT_TRUE(raced);
}

// A crash can cut the last record short. Recovery must drop that record, and the
// next acknowledged write must not be glued onto it.
TEST(Recovery, WriteAfterTornTailSurvives) {
  std::string dir = fresh_dir("torn");
  {
    ShardIndex idx(dir, test_schema(), manual());
    idx.open();
    put(idx, "a", 1);
    put(idx, "b", 1);
    std::string copy = crash_copy(dir, "torn_crash");
    auto wal = fs::path(copy) / "wal.log";
    fs::resize_file(wal, fs::file_size(wal) - 20);
    ShardIndex second(copy, test_schema(), manual());
    second.open();
    put(second, "c", 1);  // acknowledged
    std::string copy2 = crash_copy(copy, "torn_crash2");
    ShardIndex third(copy2, test_schema(), manual());
    third.open();
    EXPECT_EQ(live_name(*third.snapshot(), "a"), std::string("dish v1"));
    EXPECT_EQ(live_name(*third.snapshot(), "c"), std::string("dish v1"));
  }
}

// Ids come from users; one containing a newline must not break the log.
TEST(Recovery, DeleteOfIdWithNewlineIsReplayed) {
  std::string dir = fresh_dir("newline");
  ShardIndex idx(dir, test_schema(), manual());
  idx.open();
  put(idx, "a\nb", 1);
  idx.remove("a\nb");
  ShardIndex again(crash_copy(dir, "newline_crash"), test_schema(), manual());
  again.open();
  EXPECT_EQ(live_name(*again.snapshot(), "a\nb"), std::string(""));
}

// Updating a document must never make it disappear: readers see the old version
// until the new one is searchable.
TEST(Visibility, UpdateNeverHidesADocument) {
  std::string dir = fresh_dir("upsert");
  ShardIndex idx(dir, test_schema(), manual());
  idx.open();
  put(idx, "x", 1);
  put(idx, "y", 1);
  put(idx, "z", 1);
  idx.flush();
  put(idx, "x", 2);  // buffered, not yet refreshed
  idx.remove("y");   // publishes a snapshot
  EXPECT_NE(live_name(*idx.snapshot(), "x"), std::string(""));
  put(idx, "z", 2);
  idx.force_merge(1);
  EXPECT_NE(live_name(*idx.snapshot(), "z"), std::string(""));
}

// Random adds, updates, deletes, refreshes, flushes, merges, clean restarts and
// crashes, compared with a plain map after every step.
TEST(Recovery, RandomOperationsMatchAModel) {
  for (uint32_t seed = 1; seed <= 3; ++seed) {
    std::mt19937 rng(seed);
    std::string dir = fresh_dir("model");
    std::map<std::string, int> model;
    auto idx = std::make_unique<ShardIndex>(dir, test_schema(), manual());
    idx->open();
    int version = 0, crashes = 0;
    for (int step = 0; step < 120; ++step) {
      std::string id = "d" + std::to_string(rng() % 25);
      const char* op = "add";
      switch (rng() % 12) {
        case 0: case 1: case 2: case 3: case 4:
          put(*idx, id, ++version);
          model[id] = version;
          break;
        case 5: case 6: op = "remove"; idx->remove(id); model.erase(id); break;
        case 7: op = "refresh"; idx->refresh(); break;
        case 8: op = "flush"; idx->flush(); break;
        case 9: op = "merge"; idx->force_merge(1 + rng() % 2); break;
        case 10: {
          op = "crash";
          std::string copy = crash_copy(dir, "model_" + std::to_string(++crashes % 3));
          idx = std::make_unique<ShardIndex>(copy, test_schema(), manual());
          idx->open();
          dir = copy;
          break;
        }
        default:
          op = "restart";
          idx.reset();
          idx = std::make_unique<ShardIndex>(dir, test_schema(), manual());
          idx->open();
      }
      idx->refresh();
      auto snap = idx->snapshot();
      bool ok = snap->live_docs == model.size();
      for (auto& [k, v] : model) ok &= live_name(*snap, k) == "dish v" + std::to_string(v);
      if (!ok) {
        dctest::report_failure(__FILE__, __LINE__,
                               "seed " + std::to_string(seed) + " step " + std::to_string(step) + " after " + op);
        return;
      }
    }
  }
}

// Writers, readers, background refresh, flush and merge at once. Every document
// is only ever updated, never deleted, so every snapshot must hold exactly one
// live copy of each. Run under ThreadSanitizer as well.
TEST(Visibility, ReadersSeeExactlyOneCopyUnderLoad) {
  std::string dir = fresh_dir("stress");
  IndexOptions o = manual();
  o.background = true;
  o.refresh_ms = 2;
  o.flush_ms = 15;
  o.merge_policy = json{{"type", "log"}, {"merge_factor", 2}, {"min_merge_bytes", 1}};
  ShardIndex idx(dir, test_schema(), o);
  idx.open();
  const int ids = 40;
  for (int i = 0; i < ids; ++i) put(idx, "s" + std::to_string(i), 0);
  idx.refresh();
  std::atomic<bool> stop{false};
  std::atomic<int> missing{0}, duplicate{0}, checks{0};
  std::thread writer([&] {
    std::mt19937 rng(5);
    for (int v = 1; !stop; ++v) {
      put(idx, "s" + std::to_string(rng() % ids), v);
      if (v % 7 == 0) {
        put(idx, "tmp", v);
        idx.remove("tmp");
      }
      if (v % 20 == 0) idx.maybe_merge();
      std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
  });
  std::vector<std::thread> readers;
  for (int t = 0; t < 2; ++t)
    readers.emplace_back([&, t] {
      std::mt19937 rng(t);
      while (!stop) {
        auto snap = idx.snapshot();
        std::string n = live_name(*snap, "s" + std::to_string(rng() % ids));
        missing += n.empty();
        duplicate += n == "DUPLICATE";
        ++checks;
      }
    });
  std::this_thread::sleep_for(std::chrono::milliseconds(1500));
  stop = true;
  writer.join();
  for (auto& r : readers) r.join();
  EXPECT_GT(checks.load(), 100);
  EXPECT_EQ(missing.load(), 0);
  EXPECT_EQ(duplicate.load(), 0);
}

// If the commit after a merge fails (full disk, I/O error), the files named by
// the previous commit must survive and the index must still open.
TEST(Recovery, FailedCommitKeepsTheOldSegments) {
  std::string dir = fresh_dir("commitfail");
  ShardIndex idx(dir, test_schema(), manual());
  idx.open();
  put(idx, "a", 1);
  idx.flush();
  put(idx, "b", 1);
  idx.flush();
  fs::create_directory(fs::path(dir) / "COMMIT.tmp");  // writing the commit point now fails
  put(idx, "c", 1);
  bool threw = false;
  try {
    idx.force_merge(1);
  } catch (const std::exception&) {
    threw = true;
  }
  EXPECT_TRUE(threw);
  {
    ShardIndex again(crash_copy(dir, "commitfail_crash"), test_schema(), manual());
    fs::remove(fs::path(again.dir()) / "COMMIT.tmp");
    again.open();
    EXPECT_EQ(again.snapshot()->live_docs, uint64_t(3));
  }
  fs::remove(fs::path(dir) / "COMMIT.tmp");
  idx.force_merge(1);  // and the running index recovers once the disk does
  ShardIndex again(crash_copy(dir, "commitfail_crash"), test_schema(), manual());
  again.open();
  EXPECT_EQ(again.snapshot()->live_docs, uint64_t(3));
  EXPECT_EQ(again.snapshot()->segments.size(), size_t(1));
}

// Every prefix of a log is a state a crash can leave: recovery keeps exactly the
// complete records, and one flipped byte never yields a damaged document.
TEST(Wal, EveryCutKeepsTheCompleteRecords) {
  std::string dir = fresh_dir("walcut"), path = dir + "/log";
  std::vector<uint64_t> ends;
  {
    Wal w;
    w.open(path, 0);
    ends.push_back(fs::file_size(path));
    for (int i = 0; i < 12; ++i) {
      w.append(i % 3 ? 'A' : 'D', "payload \n" + std::string(i * 7, char('a' + i)));
      w.sync();
      ends.push_back(fs::file_size(path));
    }
  }
  std::string all;
  {
    std::ifstream in(path, std::ios::binary);
    all.assign(std::istreambuf_iterator<char>(in), {});
  }
  auto records = [&](const std::string& bytes) {
    std::string p = dir + "/cut";
    std::ofstream(p, std::ios::binary) << bytes;
    uint64_t visited = 0;
    auto r = Wal::replay(p, [&](char, std::string_view) { ++visited; });
    EXPECT_EQ(r.valid_bytes + r.dropped_bytes, uint64_t(bytes.size()));
    EXPECT_EQ(r.records, visited);
    return r.records;
  };
  for (size_t cut = 0; cut <= all.size(); ++cut) {
    uint64_t want = std::upper_bound(ends.begin(), ends.end(), cut) - ends.begin();
    ASSERT_EQ(records(all.substr(0, cut)), want ? want - 1 : 0);
  }
  for (size_t at = ends[0]; at < all.size(); at += 5) {
    std::string bad = all;
    bad[at] ^= 0x10;
    uint64_t intact = std::upper_bound(ends.begin(), ends.end(), at) - ends.begin() - 1;
    ASSERT_EQ(records(bad), intact);
  }
}

TEST(Recovery, OneWriterPerDirectory) {
  std::string dir = fresh_dir("lock");
  ShardIndex idx(dir, test_schema(), manual());
  idx.open();
  put(idx, "a", 1);
  idx.flush();
  bool threw = false;
  try {
    ShardIndex second(dir, test_schema(), manual());
    second.open();
  } catch (const std::exception&) {
    threw = true;
  }
  EXPECT_TRUE(threw);
  fs::create_directory(fs::path(dir) / "seg_99999999");  // a segment the writer has not committed yet
  IndexOptions ro = manual();
  ro.read_only = true;
  ShardIndex reader(dir, test_schema(), ro);
  reader.open();
  EXPECT_EQ(reader.snapshot()->live_docs, uint64_t(1));
  EXPECT_TRUE(fs::exists(fs::path(dir) / "seg_99999999"));
}

TEST(Recovery, FlushRemovesTheLogsItCovers) {
  std::string dir = fresh_dir("waldrop");
  ShardIndex idx(dir, test_schema(), manual());
  idx.open();
  auto rotated = [&] {
    int n = 0;
    for (auto& e : fs::directory_iterator(dir)) n += e.path().filename().string().rfind("wal.0", 0) == 0;
    return n;
  };
  put(idx, "a", 1);
  idx.flush();
  EXPECT_EQ(rotated(), 0);
  idx.remove("a");
  idx.flush();  // tombstones only
  EXPECT_EQ(rotated(), 0);
  EXPECT_LT(fs::file_size(fs::path(dir) / "wal.log"), uintmax_t(16));
  ShardIndex again(crash_copy(dir, "waldrop_crash"), test_schema(), manual());
  again.open();
  EXPECT_EQ(again.snapshot()->live_docs, uint64_t(0));
}

// POST /admin/merge while the background merge runs: two merges that share a source
// must not both install their output.
TEST(ShardIndex, ForcedAndBackgroundMergesDoNotDuplicate) {
  for (int attempt = 0; attempt < 4; ++attempt) {
    IndexOptions o = manual();
    o.merge_policy = json{{"type", "log"}, {"merge_factor", 2}, {"min_merge_bytes", 1 << 20}};
    ShardIndex idx(fresh_dir("overlap"), test_schema(), o);
    idx.open();
    int id = 0;
    for (int n : {1500, 1500, 4500}) {
      for (int i = 0; i < n; ++i) put(idx, "d" + std::to_string(id++), 1);
      idx.flush();
    }
    std::thread background([&] { idx.maybe_merge(); });
    std::this_thread::sleep_for(std::chrono::milliseconds(2 + 4 * attempt));
    idx.force_merge(1);
    background.join();
    ASSERT_EQ(idx.snapshot()->live_docs, uint64_t(7500));
  }
}

TEST(Recovery, DeletesSurviveACleanShutdownWithoutALog) {
  std::string dir = fresh_dir("nowal");
  IndexOptions o = manual();
  o.wal = false;
  {
    ShardIndex idx(dir, test_schema(), o);
    idx.open();
    put(idx, "a", 1);
    put(idx, "b", 1);
    idx.flush();
    idx.remove("a");
  }
  ShardIndex idx(dir, test_schema(), o);
  idx.open();
  EXPECT_EQ(idx.snapshot()->live_docs, uint64_t(1));
}
