#include <vector>
#include <cstdint>
#include <algorithm>
#include <fcntl.h>
#include <omp.h>
#include <unistd.h>
#include <cstring>
using namespace std;
// Each destination row belongs to exactly one page. Complete a 128-token window
// only when all its rows have been filled. Zero separate persistent page cache.
extern "C" int publish(const char* path,const int64_t *ids,int count,int window,char* out,int* ready,int nth,const char* hot,int sorted,int origin,int per){
 if(count>32768*16||count<=0||window<=0||window>32768||nth<=0||nth>48)return -1;
 int fd=hot?-1:open(path,O_RDONLY|O_DIRECT);
 if(!hot&&fd<0)return -2;
 int reads=0,err=0;
 const int stride=window*16;
 int sz=1;while(sz<min(stride,count)*2)sz*=2;
 vector<int> head(sz,-1),next(min(stride,count)),ord;
 vector<int> stop;
 char* scratch=(char*)aligned_alloc(4096,4096*nth);
 if(!scratch){if(fd>=0)close(fd);return -3;}
 for(int start=0;start<count;start+=stride){
   fill(head.begin(),head.end(),-1);
   ord.clear();stop.clear();
   const int len=min(stride,count-start);
   for(int i=0;i<len;i++){
     int page=int(ids[start+i]>>4);
     unsigned slot=(unsigned(page)*2654435761u)&(sz-1);
     while(head[slot]>=0&&(ids[start+head[slot]]>>4)!=page)slot=(slot+1)&(sz-1);
     if(head[slot]<0)ord.push_back(slot);
     next[i]=head[slot];head[slot]=i;
     if((i+1)%(per*16)==0||i+1==len)stop.push_back(ord.size());
   }
   reads+=ord.size();
   int lo=0;
   for(int s=0;s<int(stop.size());s++){
     int hi=stop[s];
     if(sorted)sort(ord.begin()+lo,ord.begin()+hi,[&](int x,int y){return ids[start+head[x]]<ids[start+head[y]];});
     #pragma omp parallel for schedule(dynamic,8) num_threads(nth) reduction(+:err)
     for(int q=lo;q<hi;q++){
        int first=head[ord[q]];
        int page=(ids[start+first]>>4)&0x1ffffff;
        char* buf=scratch+omp_get_thread_num()*4096;
        if(hot)memcpy(buf,hot+4096LL*page,4096);
        else if(pread(fd,buf,4096,4096LL*(page+1))!=4096){err++;continue;}
        for(int k=first;k>=0;k=next[k]){
           int pos=start+k;
           memcpy(out+256LL*pos,buf+256*(ids[pos]&15),256);
        }
     }
     if(err)break;
     __atomic_store_n(ready,origin+start+min((s+1)*per*16,len),__ATOMIC_RELEASE);
     lo=hi;
   }
   if(err)break;
 }
 free(scratch);
 if(fd>=0)close(fd);
 return err?-4:reads;
}


static inline unsigned h(int64_t k,unsigned mask){
 return unsigned((uint64_t(k)*11400714819323198485ull)>>32)&mask;
}
// Only the engine driver modifies the index, between complete step() calls.
extern "C" int admit(const int64_t *src,int n,int* slots,unsigned mask,int64_t* keys,int base,int limit,int compact){
 for(int i=0;i<n;++i){
   auto k=src[i];if(k<0||k>=160003584)return -1;
   unsigned p=h(k,mask);
   while(slots[p] && keys[slots[p]-1]!=k)p=(p+1)&mask;
   if(slots[p]&&compact)continue;
   if(base>=limit)return -2;
   keys[base++]=k;
   if(!slots[p])slots[p]=base;
 }
 return base;
}
extern "C" int locate(const int64_t* src,int n,const int* slots,unsigned mask,const int64_t* keys,int* ix){
 int needed=0;
 for(int i=0;i<n;++i){
   const auto k=src[i];unsigned p=h(k,mask);
   while(slots[p] && keys[slots[p]-1]!=k)p=(p+1)&mask;
   ix[i]=slots[p]-1;needed=max(needed,slots[p]);
 }
 return needed;
}
extern "C" void unpack(const int* ix,int n,const char* rows,char* host){
 for(int i=0;i<n;i++)if(ix[i]>=0)memcpy(host+256LL*i,rows+256LL*ix[i],256);
}
extern "C" int available(int* addr){return __atomic_load_n(addr,__ATOMIC_ACQUIRE);}
