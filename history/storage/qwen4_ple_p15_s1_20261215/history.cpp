// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include <cstring>
// Cache lifetime: one predecessor in the same synthetic session and weight table.
static inline uint32_t bucket(int64_t key,uint32_t mask){
 return uint32_t(uint64_t(key)*11400714819323198485ull >>32)&mask;
}
extern "C" int prime(const int64_t *keys,const char *src,int n,int cap,int32_t *idx,uint32_t mask,
                      int64_t *stored,char *values){
 int size=0;
 for(int i=n-1;i>=0 && size<cap;--i){
   const auto k=keys[i]; uint32_t p=bucket(k,mask);
   while(idx[p] && stored[idx[p]-1]!=k)p=(p+1)&mask;
   if(!idx[p]){
     stored[size]=k; memcpy(values+size*256,src+i*256,256);idx[p]=++size;
   }
 }
 return size;
}
extern "C" int lookup(const int64_t *keys,int n,const int32_t *idx,uint32_t mask,
                      const int64_t *stored,const char *values,char *out,int32_t *miss,int64_t *pos){
 int j=0;
 for(int i=0;i<n;++i){
   const auto k=keys[i]; uint32_t p=bucket(k,mask);
   while(idx[p] && stored[idx[p]-1]!=k)p=(p+1)&mask;
   if(idx[p]) memcpy(out+i*256,values+(idx[p]-1)*256,256);
   else {miss[j]=i;pos[j++]=4096+256*k;}
 }
 return j;
}
extern "C" void scatter(const int32_t *miss,int n,const char *packed,char *out){
 for(int i=0;i<n;++i)memcpy(out+miss[i]*256,packed+i*256,256);
}
