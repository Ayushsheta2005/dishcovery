#include "index/wal.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <array>
#include <cerrno>
#include <cstring>

#include "util/common.h"
#include "util/fs.h"

namespace dc::index {

namespace {

constexpr std::string_view kMagic = "DCWAL001";
constexpr size_t kHeader = 9;  // length, checksum, op

std::array<uint32_t, 256> make_table() {
  std::array<uint32_t, 256> t{};
  for (uint32_t i = 0; i < 256; ++i) {
    uint32_t c = i;
    for (int k = 0; k < 8; ++k) c = (c >> 1) ^ (c & 1 ? 0xEDB88320u : 0);
    t[i] = c;
  }
  return t;
}

uint32_t load32(const char* p) {
  uint32_t v;
  std::memcpy(&v, p, 4);
  return v;
}

bool write_all(int fd, const char* p, size_t n) {
  while (n) {
    ssize_t w = ::write(fd, p, n);
    if (w < 0 && errno == EINTR) continue;
    if (w <= 0) return false;
    p += w;
    n -= static_cast<size_t>(w);
  }
  return true;
}

}  // namespace

uint32_t crc32(const void* data, size_t n, uint32_t seed) {
  static const auto table = make_table();
  uint32_t c = ~seed;
  const auto* p = static_cast<const uint8_t*>(data);
  for (size_t i = 0; i < n; ++i) c = table[(c ^ p[i]) & 0xFF] ^ (c >> 8);
  return ~c;
}

Wal::~Wal() {
  if (fd_ >= 0) ::close(fd_);
}

Wal::Recovered Wal::replay(const std::string& path, const Visitor& visit) {
  Recovered r;
  std::string bytes = read_file(path);
  if (bytes.size() < kMagic.size()) {
    // A crash while the log was being created leaves a prefix of the magic.
    DC_CHECK(kMagic.substr(0, bytes.size()) == bytes, path + " is not a write-ahead log");
    r.dropped_bytes = bytes.size();
    return r;
  }
  DC_CHECK(std::string_view(bytes).substr(0, kMagic.size()) == kMagic, path + " is not a write-ahead log");
  size_t off = kMagic.size();
  while (off + kHeader <= bytes.size()) {
    uint64_t len = load32(bytes.data() + off);
    if (off + kHeader + len > bytes.size()) break;
    const char* body = bytes.data() + off + 8;  // op + payload
    if (crc32(body, 1 + len) != load32(bytes.data() + off + 4)) break;
    visit(body[0], std::string_view(body + 1, len));
    ++r.records;
    off += kHeader + len;
  }
  r.valid_bytes = off;
  r.dropped_bytes = bytes.size() - off;
  return r;
}

void Wal::open(const std::string& path, uint64_t valid_bytes) {
  std::lock_guard<std::mutex> lk(sync_mu_);
  path_ = path;
  fd_ = ::open(path.c_str(), O_WRONLY | O_CREAT | O_APPEND, 0644);
  if (fd_ < 0) fail("cannot open WAL " + path + ": " + std::strerror(errno));
  bool ok = ::ftruncate(fd_, static_cast<off_t>(valid_bytes)) == 0;
  if (valid_bytes == 0) ok = ok && write_all(fd_, kMagic.data(), kMagic.size());
  if (!ok) fail("cannot prepare WAL " + path + ": " + std::strerror(errno));
  sync_fd(fd_, path);
  sync_dir(parent_dir(path));
  synced_base_ = appended_.load();
  // Records recovered from an earlier run still need a flush, so the log is not empty.
  if (valid_bytes > kMagic.size()) appended_.fetch_add(valid_bytes - kMagic.size());
  synced_ = appended_.load();
}

void Wal::check_usable() const {
  DC_CHECK(!failed_.load(), "write-ahead log " + path_ + " failed earlier; restart the shard to recover");
}

void Wal::append(char op, std::string_view payload) {
  check_usable();
  DC_CHECK(payload.size() < (1ull << 32), "WAL record too large");
  std::string rec(kHeader, '\0');
  rec[8] = op;
  rec.append(payload);
  uint32_t len = static_cast<uint32_t>(payload.size());
  uint32_t crc = crc32(rec.data() + 8, 1 + payload.size());
  std::memcpy(rec.data(), &len, 4);
  std::memcpy(rec.data() + 4, &crc, 4);
  if (!write_all(fd_, rec.data(), rec.size())) {
    failed_.store(true);
    fail("write to WAL " + path_ + ": " + std::strerror(errno));
  }
  appended_.fetch_add(rec.size());
}

void Wal::sync_locked() {
  uint64_t target = appended_.load();
  if (synced_ >= target) return;
  check_usable();
  try {
    sync_fd(fd_, path_);
  } catch (...) {
    failed_.store(true);
    throw;
  }
  synced_ = target;
  syncs_.fetch_add(1);
}

void Wal::sync() {
  uint64_t target = appended_.load();
  std::lock_guard<std::mutex> lk(sync_mu_);
  if (synced_ < target) sync_locked();  // otherwise another caller's fsync covered us
}

void Wal::rotate(const std::string& archive_path) {
  {
    std::lock_guard<std::mutex> lk(sync_mu_);
    sync_locked();
    ::close(fd_);
    fd_ = -1;
    if (::rename(path_.c_str(), archive_path.c_str()) != 0) {
      failed_.store(true);
      fail("rename WAL " + path_ + ": " + std::strerror(errno));
    }
  }
  open(path_, 0);
}

void Wal::close() {
  std::lock_guard<std::mutex> lk(sync_mu_);
  if (fd_ >= 0) ::close(fd_);
  fd_ = -1;
}

}  // namespace dc::index
