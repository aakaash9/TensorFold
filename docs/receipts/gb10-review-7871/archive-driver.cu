#include "abi_fixture.h"
int main(int argc,char** argv) try {
    if(argc!=2)return 2;
    cudaStream_t stream;
    ck(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    auto taps=init(768*10240,1.f),hc=init(768*8192,1.f),emb=init(4096,.025f);
    {
        using Handle=std::unique_ptr<void, decltype(&ds16_close)>;
        Handle parent(ds16_open(argv[1],stream),&ds16_close);
        ok(!parent);
        ok(ds16_reset(parent.get(),0));
        int pos=0;
        for(int n: {0,1,7,16,17,24,25,128,768,768,768,1}){
            if(n){ok(ds16_absorb(parent.get(),pos,n,taps,hc));pos+=n;}
            for(int block:{2,3,5,8,12,16}) {
                int hist[5]={198,892+pos,100,210+block,112},out[16]={};
                ok(ds16_propose(parent.get(),pos,block,hist,emb,emb+2048,out));
                printf("IDS %d %d",pos,block);
                for(int i=0;i<block-1;i++)printf(" %d",out[i]);
                puts("");
            }
        }
        for(int j=0;j<4;j++){
            size_t before,after,total;
            ck(cudaStreamSynchronize(stream));
            ck(cudaMemGetInfo(&before,&total));
            Handle child(ds16_fork(parent.get()),&ds16_close);
            ok(!child);
            ck(cudaStreamSynchronize(stream));
            ck(cudaMemGetInfo(&after,&total));
            printf("FORK %d delta %lld\n",j,(long long)before-(long long)after);
            int hist[5]={198,100,892,210,112},one[16]={},two[16]={},three[16]={};
            ok(ds16_propose(parent.get(),pos,16,hist,emb,emb+2048,one));
            ok(ds16_reset(child.get(),1048576-64));
            ok(ds16_absorb(child.get(),1048576-64,24,taps,hc));
            ok(ds16_propose(child.get(),1048576-40,16,hist,emb,emb+2048,two));
            ok(ds16_propose(parent.get(),pos,16,hist,emb,emb+2048,three));
            expect(!memcmp(one,three,sizeof one) && memcmp(one,two,sizeof one),"cross lane alias");
            expect(ds16_absorb(child.get(),1048576-40,41,taps,hc)<0,"overflow");
            expect(ds16_reset(child.get(),1048577)<0,"invalid reset");
        }
    }
    ck(cudaFree(taps));ck(cudaFree(hc));ck(cudaFree(emb));ck(cudaStreamDestroy(stream));
    puts("PASS linked archive");
    return 0;
} catch(const std::exception& e){fprintf(stderr,"FAIL %s\n",e.what());return 1;}
