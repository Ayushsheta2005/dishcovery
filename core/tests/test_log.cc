#include <atomic>
#include <string>
#include <thread>
#include <vector>

#include "testing.h"
#include "util/log.h"

// std::localtime returns one buffer shared by the whole process, so two threads
// logging at once could print each other's time.
TEST(Log, TimestampsFromManyThreads) {
  const int n = 4;
  std::vector<std::time_t> times;
  std::vector<std::string> want;
  for (int i = 0; i < n; ++i) {
    times.push_back(1700000000 + i * 40000000);
    want.push_back(dc::log_timestamp(times.back()));
  }
  std::atomic<int> wrong{0};
  std::vector<std::thread> threads;
  for (int i = 0; i < n; ++i)
    threads.emplace_back([&, i] {
      for (int k = 0; k < 20000; ++k) wrong += dc::log_timestamp(times[i]) != want[i];
    });
  for (auto& t : threads) t.join();
  EXPECT_EQ(wrong.load(), 0);
}
