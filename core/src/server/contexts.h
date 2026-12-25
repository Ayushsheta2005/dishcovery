// Point-in-time contexts: keeps the snapshot of a phase-1 search alive for its
// phase 2. All contexts live equally long, so ids are also in expiry order and
// every call can drop the expired ones from the front.
#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>

namespace dc::server {

template <class T>
class Contexts {
 public:
  // `first_id` should differ between runs, so that an id from before a restart is
  // unknown instead of naming another request's snapshot.
  Contexts(uint64_t ttl_ns, size_t capacity, uint64_t first_id)
      : ttl_ns_(ttl_ns), capacity_(capacity), next_id_(first_id) {}

  uint64_t put(std::shared_ptr<const T> value, uint64_t now_ns) {
    std::lock_guard<std::mutex> lk(mu_);
    drop_expired(now_ns);
    while (!live_.empty() && live_.size() >= capacity_) live_.erase(live_.begin());  // oldest first
    const uint64_t id = next_id_++;
    live_.emplace_hint(live_.end(), id, Entry{std::move(value), now_ns + ttl_ns_});
    return id;
  }

  std::shared_ptr<const T> get(uint64_t id, uint64_t now_ns) {
    std::lock_guard<std::mutex> lk(mu_);
    drop_expired(now_ns);
    auto it = live_.find(id);
    return it == live_.end() ? nullptr : it->second.value;
  }

  size_t size(uint64_t now_ns) {
    std::lock_guard<std::mutex> lk(mu_);
    drop_expired(now_ns);
    return live_.size();
  }

 private:
  struct Entry {
    std::shared_ptr<const T> value;
    uint64_t expires_ns;
  };
  void drop_expired(uint64_t now_ns) {
    while (!live_.empty() && live_.begin()->second.expires_ns < now_ns) live_.erase(live_.begin());
  }

  std::mutex mu_;
  std::map<uint64_t, Entry> live_;
  const uint64_t ttl_ns_;
  const size_t capacity_;
  uint64_t next_id_;
};

}  // namespace dc::server
