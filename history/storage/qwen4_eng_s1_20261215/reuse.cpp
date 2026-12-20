// SPDX-License-Identifier: Apache-2.0
// Per-prompt map, no cross-request content or persistent KV references.
#include <cstdint>
#include <cstring>
extern "C" int build(const int64_t* keys, int begin, int end, int32_t* index,
                     uint32_t mask, int32_t* from, int64_t* pos, int reuse) {
  int count=0;
  for (int i=begin; i<end; ++i) {
    const uint64_t key=keys[i];
    uint32_t slot=(key*11400714819323198485ull >> 32)&mask;
    while(index[slot] && keys[index[slot]-1]!=keys[i]) slot=(slot+1)&mask;
    if(!index[slot]) {
      index[slot]=i+1;
      from[i]=-(++count);
      pos[count-1]=4096+256*keys[i];
    } else from[i]=index[slot]-1;
  }
  if(!reuse) std::memset(index,0,(mask+1)*sizeof(int32_t));
  return count;
}
extern "C" void place(int begin, int end, const int32_t* from, const char* packed, char* out) {
  for(int i=begin;i<end;++i) {
    int src=from[i];
    std::memcpy(out+256*i,src<0 ? packed+256*(-1-src) : out+256*src,256);
  }
}
