// Write-ahead log of one shard.
//
// File layout: "DCWAL001", then records
//
//   u32 length of payload | u32 CRC-32 of (op, payload) | u8 op | payload
//
// The checksum tells a complete record from the torn tail a crash can leave.
// open() keeps the valid prefix and truncates the rest, so new records are never
// appended behind garbage where recovery could not reach them.
//
// append() hands the record to the kernel, which survives a killed process.
// sync() waits until everything appended so far is on stable storage, which also
// survives a power cut. Concurrent callers share one fsync (group commit).
// After a failed write or fsync the log refuses further records: the kernel may
// have dropped the dirty pages, so a later fsync succeeding would prove nothing.
#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <string_view>

namespace dc::index {

uint32_t crc32(const void* data, size_t n, uint32_t seed = 0);

class Wal {
 public:
  using Visitor = std::function<void(char op, std::string_view payload)>;
  struct Recovered {
    uint64_t records = 0;
    uint64_t valid_bytes = 0;    // length of the usable prefix
    uint64_t dropped_bytes = 0;  // torn or corrupt bytes behind it
  };

  ~Wal();

  // Visits every intact record in order. Throws if the file is not a log.
  static Recovered replay(const std::string& path, const Visitor& visit);

  // Opens `path` for appending after its first `valid_bytes` (0 = start a new log).
  void open(const std::string& path, uint64_t valid_bytes);
  bool is_open() const { return fd_ >= 0; }
  bool empty() const { return appended_.load() == synced_base_; }

  void append(char op, std::string_view payload);  // callers serialise appends
  void sync();                                     // safe to call from any thread

  // Syncs and closes the current file, renames it to `archive_path`, starts a new one.
  void rotate(const std::string& archive_path);
  void close();

  uint64_t syncs() const { return syncs_.load(); }

 private:
  void sync_locked();
  void check_usable() const;

  std::string path_;
  int fd_ = -1;
  std::atomic<uint64_t> appended_{0};  // bytes ever handed to the kernel
  uint64_t synced_base_ = 0;           // value of appended_ when the current file was started
  std::mutex sync_mu_;                 // one fsync at a time; guards synced_ and swaps of fd_
  uint64_t synced_ = 0;
  std::atomic<bool> failed_{false};
  std::atomic<uint64_t> syncs_{0};
};

}  // namespace dc::index
