// SPDX-License-Identifier: Apache-2.0
// Read-only Linux AIO backend for sorted PLE rows. No liburing dependency.
#include <linux/aio_abi.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace {
constexpr size_t page = 4096, depth = 16, cap = 16;
struct Request {
  const int64_t *fd, *base, *shard, *id;
  size_t count, width, shards;
  unsigned char *out;
};
struct Slot {
  iocb cb;
  size_t first, end;
  alignas(page) unsigned char buf[2 * page];
};
struct Channel {
  aio_context_t ctx = 0;
  Slot slots[depth];
  ~Channel() { if (ctx) syscall(SYS_io_destroy, ctx); }

  int run(const Request &r, size_t cur, size_t end) {
    if (!ctx && syscall(SYS_io_setup, depth, &ctx)) return errno;
    iocb *list[depth];
    io_event done[depth];
    size_t free[depth], avail = depth;
    for (size_t k=0;k<depth;++k) free[k]=k;
    // Each contiguous worker partition owns disjoint destination rows.
    while (cur < end || avail != depth) {
      size_t n = 0;
      while (avail && cur < end) {
        size_t k=free[--avail];
        auto &s=slots[k];
        auto shard=r.shard[cur];
        auto off=r.base[shard]+r.id[cur]*r.width;
        auto start=off & ~(page-1);
        auto len=((off-start+r.width+page-1)/page)*page;
        s.first=cur++;
        while (cur<end && r.shard[cur]==shard &&
               r.base[shard]+r.id[cur]*r.width+r.width<=start+len) ++cur;
        s.end=cur;
        s.cb={};
        s.cb.aio_data=k;
        s.cb.aio_lio_opcode=IOCB_CMD_PREAD;
        s.cb.aio_fildes=r.fd[shard];
        s.cb.aio_offset=start;
        s.cb.aio_nbytes=len;
        s.cb.aio_buf=reinterpret_cast<uintptr_t>(s.buf);
        list[n++]=&s.cb;
      }
      for (size_t i=0;i<n;) {
        auto m=syscall(SYS_io_submit,ctx,n-i,list+i);
        if (m<0 && errno==EINTR) continue;
        if (m<=0) return m<0?errno:EIO;
        i+=m;
      }
      long got;
      do { got=syscall(SYS_io_getevents,ctx,1,depth-avail,done,nullptr); }
      while (got<0 && errno==EINTR);
      if (got<=0) return got<0?errno:EIO;
      for (long j=0;j<got;++j) {
        auto &ev=done[j];
        if (ev.res<0) return -ev.res;
        auto &s=slots[ev.data];
        for (size_t t=s.first;t<s.end;++t) {
          auto rel=r.base[r.shard[t]]+r.id[t]*r.width-s.cb.aio_offset;
          if (rel+r.width>static_cast<size_t>(ev.res)) return ENODATA;
          memcpy(r.out+t*r.width,s.buf+rel,r.width);
        }
        free[avail++]=ev.data;
      }
    }
    return 0;
  }
  void reset() {
    if (ctx) { syscall(SYS_io_destroy,ctx); ctx=0; }
  }
};

class Pool {
  std::mutex serialize,mu;
  std::condition_variable work,finish;
  bool exiting=false;
  unsigned generation=0;
  size_t active=0,pending=0;
  int rc=0;
  Request req{};
  std::vector<std::thread> threads;
  std::array<Channel,cap> channels;
  void worker(size_t i) {
    unsigned seen=0;
    std::unique_lock<std::mutex> lk(mu);
    for (;;) {
      work.wait(lk,[&]{return exiting || generation!=seen;});
      if (exiting) return;
      seen=generation;
      if (i>=active) continue;
      auto lo=req.count*i/active,hi=req.count*(i+1)/active;
      lk.unlock();
      int e=channels[i].run(req,lo,hi);
      if (e) channels[i].reset(); // drain outstanding DMA before reusing slots
      lk.lock();
      if (e) rc=e;
      if (!--pending) finish.notify_one();
    }
  }
 public:
  ~Pool(){
    { std::lock_guard<std::mutex> g(mu); exiting=true; }
    work.notify_all();
    for (auto &t:threads) t.join();
  }
  int read(const Request &r) {
    if (!r.count) return 0;
    if (!r.width || r.width>page || r.count>SIZE_MAX/r.width) return EINVAL;
    for (size_t i=0;i<r.count;++i) {
      size_t s=r.shard[i];
      if (s>=r.shards || r.base[s]<0 || r.fd[s]<0 || r.id[i]<0 ||
          uint64_t(r.id[i])>uint64_t(INT64_MAX-r.base[s])/r.width ||
          (i && (r.shard[i-1]>r.shard[i] ||
           (r.shard[i-1]==r.shard[i] && r.id[i-1]>r.id[i])))) return EINVAL;
    }
    std::lock_guard<std::mutex> g(serialize);
    std::unique_lock<std::mutex> lk(mu);
    if (threads.empty()) threads.reserve(cap);
    while (threads.size()<cap) threads.emplace_back(&Pool::worker,this,threads.size());
    req=r; rc=0; active=pending=std::min(cap,1+(r.count-1)/depth);
    ++generation;
    work.notify_all();
    finish.wait(lk,[&]{return !pending;});
    return rc;
  }
};
} // namespace
extern "C" int flashple_read(const int64_t *fd,const int64_t *base,
  const int64_t *shard,const int64_t *id,size_t n,size_t width,
  size_t shards,unsigned char *out) noexcept {
  try {
    static Pool pool;
    return pool.read({fd,base,shard,id,n,width,shards,out});
  } catch (...) { return ENOMEM; }
}
