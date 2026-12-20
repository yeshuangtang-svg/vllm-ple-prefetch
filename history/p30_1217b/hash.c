#include <stdint.h>
#include <stddef.h>
// Match CUDA two's complement wrap and signed remainder; prompt starts at index 0.
void hashids(const int32_t* x,int begin,int n,int eos,const int64_t* m,
             const int64_t* size,const int64_t* offset,int64_t* out){
 for(int i=begin;i<begin+n;i++){
  uint64_t a=x[i], b=i?x[i-1]:eos, c=i>=2&&b!=eos?x[i-2]:eos;
  uint64_t h=(a*m[0])^(b*m[1]), k=h^(c*m[2]);
  for(int j=0;j<16;j++){
   int64_t r=(int64_t)(j<8?h:k)%size[j];
   *out++=offset[j]+r+(r<0?size[j]:0);
  }
 }
}
