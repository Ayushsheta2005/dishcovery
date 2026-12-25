#include "server/contexts.h"
#include "testing.h"

using dc::server::Contexts;

TEST(Contexts, ExpiredSnapshotsAreReleased) {
  Contexts<int> c(100, 1000, 7);
  auto snap = std::make_shared<const int>(1);
  uint64_t id = c.put(snap, 0);
  EXPECT_EQ(id, uint64_t(7));
  EXPECT_TRUE(c.get(id, 100) == snap);
  EXPECT_EQ(c.size(101), size_t(0));  // no later request needed to free it
  EXPECT_EQ(snap.use_count(), 1L);
  EXPECT_TRUE(c.get(id, 101) == nullptr);
}

TEST(Contexts, FullTableDropsTheOldest) {
  Contexts<int> c(1000, 3, 1);
  auto snap = std::make_shared<const int>(1);
  uint64_t first = c.put(snap, 0);
  uint64_t last = 0;
  for (int i = 1; i < 4; ++i) last = c.put(snap, i);
  EXPECT_TRUE(c.get(first, 4) == nullptr);
  EXPECT_TRUE(c.get(last, 4) == snap);
  EXPECT_EQ(c.size(4), size_t(3));
}
