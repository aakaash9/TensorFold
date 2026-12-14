#include <cuda.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <random>
#include <vector>
#define CHECK(call) do { CUresult rc=(call);if (rc!=CUDA_SUCCESS){fprintf(stderr,"line %d cuda status %d\n",__LINE__,int(rc));exit(1);}}while(0)
using Bytes=std::vector<uint8_t>;
static void put(Bytes& b,size_t i,float v) {
  uint32_t u;memcpy(&u,&v,4); b[i]=uint8_t(u>>16);b[i+1]=uint8_t(u>>24);
}
static CUdeviceptr alloc(size_t n){ CUdeviceptr p;CHECK(cuMemAlloc(&p,n));return p; }
int main(int argc,char**argv) {
 if(argc!=3)return 9;
 CHECK(cuInit(0));CUdevice dev;CHECK(cuDeviceGet(&dev,0));
 CUcontext ctx;CHECK(cuDevicePrimaryCtxRetain(&ctx,dev));CHECK(cuCtxSetCurrent(ctx));
 CUstream stream;CHECK(cuStreamCreate(&stream,CU_STREAM_NON_BLOCKING));
 CUmodule mods[2];CUfunction funcs[2];CUevent a,b;CHECK(cuEventCreate(&a,0));CHECK(cuEventCreate(&b,0));
 for(int i=0;i<2;++i){ CHECK(cuModuleLoad(&mods[i],argv[i+1]));CHECK(cuModuleGetFunction(&funcs[i],mods[i],"tf_qwen4_hcn_downact_k256")); }
 constexpr int M=128, K=8192, N=256;const int guards=64;
 Bytes xb(2*M*K+128),wb(2*N*K+128),sb(N*K/32+128),bb(sb.size()),out(2*M*N+128),ref(out.size()),guard(out.size(),0xA5);
 auto x0=alloc(xb.size()),w0=alloc(wb.size()),s0=alloc(sb.size()),b0=alloc(bb.size()),o0=alloc(out.size());
 std::mt19937 rng(7821);
 for(int i=0;i<2*M*K+128;i+=2)put(xb,i,float(int(rng()%8192)-4096)/4096);
 for(size_t i=0;i+1<sb.size();i+=2){put(sb,i,1.f/128);put(bb,i,-.5f);}
 CHECK(cuMemcpyHtoD(s0,sb.data(),sb.size())); CHECK(cuMemcpyHtoD(b0,bb.data(),bb.size()));
 int total=0;
 for(int mode=0;mode<2;++mode)for(int off : {0,2,14,3}){
   int xo=guards+2*(off%7),wo=guards+off,yo=guards+2*(off%5);
   auto x=x0+xo,w=w0+wo,y=o0+yo,sc=s0+guards,bi=b0+guards;
   void* args[]={&x,&w,&sc,&bi,&y,&mode};
   if(mode){for(auto &z:wb)z=uint8_t(rng());}
   else for(int j=0;j<N*K;++j)put(wb,wo+2*j,float(int(rng()%4096)-2048)/2048);
   CHECK(cuMemcpyHtoD(w0,wb.data(),wb.size()));
   for(int special=0;special<2;++special){
     Bytes input=xb;
     if(special)for(int i=0;i<M;++i){const uint16_t nf[]={0x7fc1,0x7f80,0xff80,0x8000};memcpy(input.data()+xo+2*(i*K+((i*73+63)%K)),&nf[i%4],2);}
     CHECK(cuMemcpyHtoD(x0,input.data(),input.size()));
     for(int rows : {1,2,3,4,5,7,8,9,15,16,17,31,33,63,127,128}){
       auto launch=[&](int arm){CHECK(cuLaunchKernel(funcs[arm],N,rows,1,256,1,1,0,stream,args,nullptr));};
       for(int arm:{0,1}){
         CHECK(cuMemcpyHtoD(o0,guard.data(),guard.size())); launch(arm);CHECK(cuStreamSynchronize(stream));
         CHECK(cuMemcpyDtoH(out.data(),o0,out.size()));
         if(memcmp(guard.data(),out.data(),yo) || memcmp(guard.data()+yo+2*rows*N,out.data()+yo+2*rows*N,out.size()-yo-2*rows*N)){
           fprintf(stderr,"guard overwritten arm=%d mode=%d offset=%d rows=%d\n",arm,mode,off,rows);return 2;
         }
         if(!arm)ref=out;
         if(ref!=out){fprintf(stderr,"mismatch mode=%d offset=%d rows=%d special=%d\n",mode,off,rows,special);return 3;}
       }
       ++total;
       if(!special && !off && (rows==1||rows==4||rows==16||rows==128)){
         int reps=rows<=4?300:rows==16?100:20;
         printf("mode=%s rows=%d microseconds_ABBA",mode?"mlx8":"bf16",rows);
         for(int arm:{0,1,1,0}){
           for(int j=0;j<8;++j)launch(arm);
           CHECK(cuEventRecord(a,stream));for(int j=0;j<reps;++j)launch(arm);
           CHECK(cuEventRecord(b,stream)); CHECK(cuEventSynchronize(b));float ms;CHECK(cuEventElapsedTime(&ms,a,b));
           printf(" %.3f",ms*1000/reps);
         }
         puts("");
       }
     }
   }
 }
 printf("exact %d cases, output guards intact\n",total);
 CHECK(cuEventDestroy(a));CHECK(cuEventDestroy(b));for(auto p:{x0,w0,s0,b0,o0})CHECK(cuMemFree(p));
 for(auto mod:mods)CHECK(cuModuleUnload(mod));CHECK(cuStreamDestroy(stream));CHECK(cuDevicePrimaryCtxRelease(dev));
}
