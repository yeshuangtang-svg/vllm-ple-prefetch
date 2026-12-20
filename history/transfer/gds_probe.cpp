#include <cufile.h>
#include <cuda_runtime.h>
#include <vector>
#include <fcntl.h>
#include <unistd.h>
#include <cstdio>
#include <cstring>
#define CUF(x) do{auto err=(x);printf("%s: %d\n",#x,(int)err.err);if(err.err!=CU_FILE_SUCCESS)return 2;}while(0)
#define CUDA(x) do{auto e=(x);if(e!=cudaSuccess){printf("cuda %s\n",cudaGetErrorString(e));return 3;}}while(0)
int main(int argc,char**argv){
 if(argc!=2)return 1;
 int fd=open(argv[1],O_DIRECT|O_RDONLY); if(fd<0)return 4;
 const size_t n=1048576;
 CUDA(cudaSetDevice(0));
 void* data=nullptr;
 CUDA(cudaMalloc(&data,n));
 CUF(cuFileDriverOpen());
 CUfileDescr_t desc={};desc.handle.fd=fd;desc.type=CU_FILE_HANDLE_TYPE_OPAQUE_FD;
 CUfileHandle_t handle;
 CUF(cuFileHandleRegister(&handle,&desc));
 CUF(cuFileBufRegister(data,n,0));
 std::vector<unsigned char> back(n);
 void* golden=nullptr;if(posix_memalign(&golden,4096,n))return 5;
 for(int k=0;k<3;++k){
  off_t p=4096LL+k*1024LL*1024*1024;
  auto r=cuFileRead(handle,data,n,p,0);printf("read=%ld\n",(long)r);
  if(r!=n||pread(fd,golden,n,p)!=n)return 6;
  CUDA(cudaMemcpy(back.data(),data,n,cudaMemcpyDeviceToHost));
  if(memcmp(golden,back.data(),n))return 7;
 }
 printf("3x1MiB byte checks passed; this alone does not prove direct I/O to GPU.\n");
 cuFileBufDeregister(data);cuFileHandleDeregister(handle);cuFileDriverClose();
 cudaFree(data);close(fd);free(golden);
}
