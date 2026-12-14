// Compare the production q4_route entry in the two server fatbins.
#include <cuda.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#define CU(call) do { CUresult rc=(call);if (rc!=CUDA_SUCCESS){fprintf(stderr,"line %d cuda status %d\n",__LINE__,int(rc));exit(1);}}while(0)
static unsigned short bf(float x) { unsigned u; memcpy(&u, &x, 4); return (unsigned short)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16); }
int main(int argc, char **argv) {
 if(argc!=3)return 2;
 CU(cuInit(0));CUdevice dev;CU(cuDeviceGet(&dev,0));CUcontext ctx;CU(cuDevicePrimaryCtxRetain(&ctx,dev));CU(cuCtxSetCurrent(ctx));
 CUmodule mods[2];CUfunction fn[2];
 constexpr int rows=65536, e=256, top=8;
 for(int k=0;k<2;k++){CU(cuModuleLoad(&mods[k],argv[k+1]));CU(cuModuleGetFunction(&fn[k],mods[k],"q4_route"));}
    std::vector<unsigned short> h((size_t)rows * e);
    std::mt19937 rng(1234);
    std::normal_distribution<float> normal(0.0f, 3.0f);
    const unsigned short special[] = {0x7fc0, 0xffc0, 0x7f80, 0xff80, 0x0000, 0x8000, 0x7f81, 0x3f80, 0xbf80, 0x0001, 0x8001};
    for (int r = 0; r < rows; ++r) {
        const int kind = r % 8;
        for (int i = 0; i < e; ++i) {
            unsigned short v;
            if (kind == 0) v = bf(normal(rng)); // plain logits (bf16 ties already occur)
            else if (kind == 1) v = bf(float(int(rng() % 5)) - 2.0f); // five values: ties everywhere
            else if (kind == 2) v = (unsigned short)rng(); // every bit pattern
            else if (kind == 3) v = rng() % 16 == 0 ? special[rng() % 11] : bf(normal(rng));
            else if (kind == 4) v = special[rng() % 11]; // specials only
            else if (kind == 5) v = rng() % 64 == 0 ? 0x7fc0 : bf(float(int(rng() % 3))); // few NaN among ties
            else if (kind == 6) v = bf(1.0f); // one value: the first eight indices
            else v = bf(normal(rng) * 40.0f); // wide: exp underflow in the softmax
            h[(size_t)r * e + i] = v;
        }
    }
 for (int i=0;i<e;i++) {
   h[0*e+i]=(i&1)?0x8000:0;
   h[1*e+i]=(i%3==0)?0x7fc0:0x7f80;
   h[2*e+i]=(i==3||i==45)?0xffc0:0x3f80;
 }
 CUdeviceptr x,ids,w;CU(cuMemAlloc(&x,h.size()*2));CU(cuMemAlloc(&ids,rows*top*4));CU(cuMemAlloc(&w,rows*top*2));
 CU(cuMemcpyHtoD(x,h.data(),h.size()*2));
 std::vector<int> index[2];std::vector<unsigned short> wt[2], check(h.size());
 for(int k=0;k<2;k++){
   index[k].resize(rows*top);wt[k].resize(rows*top);
   CU(cuMemsetD8(ids,0xfa+k,rows*top*4));CU(cuMemsetD8(w,0xab+k,rows*top*2));
   void* args[]={&x,&ids,&w};
   CU(cuLaunchKernel(fn[k],rows,1,1,k?256:1,1,1,0,nullptr,args,nullptr));CU(cuCtxSynchronize());
   CU(cuMemcpyDtoH(index[k].data(),ids,rows*top*4));CU(cuMemcpyDtoH(wt[k].data(),w,rows*top*2));
   CU(cuMemcpyDtoH(check.data(),x,h.size()*2));if(check!=h)return 4;
 }
 size_t idbad=0,wbad=0,bounds=0,nans=0;
 for(auto v:h)nans+=((v&0x7fff)>0x7f80);
 for(int i=0;i<rows*top;i++){idbad+=index[0][i]!=index[1][i];wbad+=wt[0][i]!=wt[1][i];bounds+=index[1][i]<0||index[1][i]>=e;}
 for(int j=0;j<top;j++)if(index[1][j]!=j||index[1][top+j]!=j*3||index[1][top*2+j]!=(j==0?3:(j==1?45:(j<5?j-2:j-1))))return 5;
 printf("rows=%d NaN_inputs=%zu picks=%d id_diffs=%zu weight_diffs=%zu invalid_ids=%zu signed_zero_and_NaN_ties=pass\n",rows,nans,rows*top,idbad,wbad,bounds);
 return (!nans||idbad||wbad||bounds)?1:0;
}
