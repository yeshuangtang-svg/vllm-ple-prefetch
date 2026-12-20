// Offline fault injection. No real AIO, GPU or model files are accessed.
#include <Python.h>
#include <linux/aio_abi.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <atomic>
#include <cerrno>
#include <cassert>
#include <cstring>
#include <cstdio>
#include <thread>
#include <vector>
#include <system_error>

static std::atomic<int> contexts{0}, pending_io{0}, created{0};
static thread_local std::vector<iocb*> submitted;
enum Mode {normal, init_failure, partial, event_error, short_read, thread_failure};
static Mode mode = normal;
static int thread_limit = 0;

static long fake_setup(size_t, aio_context_t *ctx) {
  if(mode==init_failure){errno=EAGAIN;return -1;}
  ++contexts;*ctx=1;return 0;
}
static long fake_destroy(aio_context_t) {
  --contexts; pending_io-=submitted.size();submitted.clear();return 0;
}
static long fake_submit(aio_context_t,size_t count,iocb** in) {
  if(mode==partial && !submitted.empty()){errno=EIO;return -1;}
  if(mode==partial)count=1;
  for(size_t i=0;i<count;i++){submitted.push_back(in[i]);++pending_io;}
  return count;
}
static long fake_events(aio_context_t,int,size_t limit,io_event* out, std::nullptr_t) {
  assert(!submitted.empty() && limit);
  auto* op=submitted.back();submitted.pop_back();--pending_io;
  out[0]={};out[0].data=op->aio_data;
  out[0].res= mode==event_error?-EIO:(mode==short_read?7:long(op->aio_nbytes));
  std::memset(reinterpret_cast<void*>(op->aio_buf),op->aio_offset/4096,op->aio_nbytes);
  return 1;
}
static void before_start() {
  if(mode==thread_failure && ++created>thread_limit)
    throw std::system_error(std::make_error_code(std::errc::resource_unavailable_try_again));
}
#define SYS_CALL_(n, ...) fake_##n(__VA_ARGS__)
#define syscall(n,...) fake_##n(__VA_ARGS__)
#define fake_SYS_io_setup fake_setup
#define fake_SYS_io_destroy fake_destroy
#define fake_SYS_io_submit fake_submit
#define fake_SYS_io_getevents fake_events
#include "test_reader.inc"
#undef syscall

int main(){
 int64_t fd=7,base=0,shards[512]={},ids[512];
 std::vector<unsigned char> out(512*4096);
 for(int i=0;i<512;++i)ids[i]=i;
 Request r{&fd,&base,shards,ids,128,4096,1,out.data()};
 for(int epoch=0;epoch<8;++epoch) {
  Pool p;
  mode=thread_failure;created=0;thread_limit=2;
  bool failed=false;
  try {p.read(r);} catch(const std::system_error&){failed=true;}
  assert(failed);
  mode=init_failure;assert(p.read(r)==EAGAIN);
  mode=partial;assert(p.read(r)==EIO);assert(!pending_io&&!contexts);
  mode=event_error;assert(p.read(r)==EIO);assert(!pending_io&&!contexts);
  mode=short_read;assert(p.read(r)==ENODATA);assert(!pending_io&&!contexts);
  mode=normal;
  for(auto rows:{1,3,256,512,16,128}){
   r.count=rows;
   assert(p.read(r)==0);assert(!pending_io);
   for(int i=0;i<rows;++i)assert(out[i*4096]==(unsigned char)i);
  }
 }
 assert(!contexts&&!pending_io);
 puts("PASS: 8 pool cycles, thread creation failure, io_setup failure, partial submit, event error, short read, 48 successful variable-size recovery batches, 0 outstanding mock events/contexts");
}
