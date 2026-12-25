// What a durable acknowledgement costs: concurrent writers each add a document and
// wait until it is safe, with no log, a log in the page cache, and a synced log.
//
//   bench_ingest --docs FILE [--schema FILE] [--seconds 3] [--threads 1,8,32] [--work DIR]
#include <atomic>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <sstream>
#include <thread>

#include "index/document.h"
#include "index/shard_index.h"
#include "util/args.h"
#include "util/histogram.h"
#include "util/timer.h"

using namespace dc;

int main(int argc, char** argv) {
  Args a(argc, argv);
  if (!a.has("docs")) {
    std::cerr << "usage: bench_ingest --docs FILE [--schema FILE] [--seconds 3] [--threads 1,8,32] [--work DIR]\n";
    return 2;
  }
  index::Schema schema = a.has("schema") ? index::Schema::load(a.str("schema")) : index::Schema::default_schema();
  schema.vector_dim = 0;
  std::vector<json> docs;
  std::ifstream in(a.str("docs"));
  for (std::string line; docs.size() < 20000 && std::getline(in, line);) docs.push_back(json::parse(line));
  DC_CHECK(!docs.empty(), "no documents");
  const double seconds = a.real("seconds", 3);
  const std::string work = a.str("work", (std::filesystem::temp_directory_path() / "dc_bench_ingest").string());

  std::vector<int> threads;
  std::stringstream ts(a.str("threads", "1,8,32"));
  for (std::string t; std::getline(ts, t, ',');) threads.push_back(std::stoi(t));
  struct Mode {
    const char* name;
    bool wal, sync;
  };
  for (int n : threads)
    for (Mode m : {Mode{"no_log", false, false}, Mode{"log_unsynced", true, false}, Mode{"log_synced", true, true}}) {
      std::filesystem::remove_all(work);
      index::IndexOptions io;
      io.wal = m.wal;
      io.wal_sync = m.sync;
      io.flush_ms = 1u << 30;  // time the log, not segment writes
      index::ShardIndex idx(work, schema, io);
      idx.open();
      std::atomic<uint64_t> done{0};
      std::atomic<bool> stop{false};
      Histogram lat;
      std::vector<std::thread> pool;
      Stopwatch wall;
      for (int t = 0; t < n; ++t)
        pool.emplace_back([&, t] {
          for (uint64_t i = t; !stop.load(std::memory_order_relaxed); i += n) {
            const json& src = docs[i % docs.size()];
            json d = src;
            d["id"] = src["id"].get<std::string>() + "~" + std::to_string(i);
            Stopwatch sw;
            idx.add(index::parse_document(d, schema), d.dump());
            idx.sync();
            lat.record(sw.elapsed_us());
            done.fetch_add(1, std::memory_order_relaxed);
          }
        });
      std::this_thread::sleep_for(std::chrono::duration<double>(seconds));
      stop.store(true);
      for (auto& t : pool) t.join();
      const double s = wall.elapsed_s();
      std::cout << json{{"bench", "ingest"},          {"mode", m.name},
                        {"writers", n},               {"docs_per_second", done.load() / s},
                        {"ack_p50_us", lat.percentile(0.5)}, {"ack_p99_us", lat.percentile(0.99)},
                        {"syncs", idx.stats()["wal_syncs"]}, {"docs", done.load()}}
                       .dump()
                << std::endl;
    }
  std::filesystem::remove_all(work);
  return 0;
}
