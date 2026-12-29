#include "index-fixture.hpp"

#include <bit>
#include <numeric>
#include <string>
#include <limits>

template<typename F>double us(F go,int reps){
    cudaEvent_t a,b; CU(cudaEventCreate(&a));CU(cudaEventCreate(&b));
    go();CU(cudaEventRecord(a));
    for(int i=0;i<reps;i++)go();
    CU(cudaEventRecord(b));CU(cudaEventSynchronize(b));float ms;
    CU(cudaEventElapsedTime(&ms,a,b));CU(cudaEventDestroy(a));CU(cudaEventDestroy(b));
    return ms*1000/reps;
}

void score(int blocks,int rows,int seed,int reps,int stride=128,int head=0) {
    auto shape=qsa_real_shapes();
    int pitch=(blocks+65)/64*64;
    const int dim=128,cap=2112,capacity=(blocks-head)*3/8;
    Array<float> pooled(blocks*dim),dead(dim),q(rows*512);
    Array<uint16_t> packed((blocks+1)*dim),prefix((capacity+1)*dim);
    Array<float> a(rows*pitch),b(rows*pitch);
    Array<int32_t> steps(rows*kStepCount),ia(rows*cap),ib(rows*cap);
    auto room=qsa_block_topk_part_scratch_bytes(rows,pitch);
    Array<uint8_t> scratch((int)room+32);
    std::mt19937 rng(913 + seed);
    std::normal_distribution<float> nd(0,1);
    for(auto& x:pooled.v)x=nd(rng);
    for(auto& x:q.v)x=nd(rng);
    for(auto& x:dead.v)x=nd(rng);
    if(seed<0){
        for(int i=0;i<16;++i) pooled.v[128+i]=std::bit_cast<float>(0x3f808000u+(unsigned(i)<<16));
        for(int j=0;j<512;++j)q.v[j]=0;
    }
    for(int r=0;r<rows;r++) {
        int n=4*blocks-rows+1+r;
        auto t=steps.v.data()+r*kStepCount;
        t[kStepPos]=n-1;t[kStepNKv]=n;t[kStepWidth]=qsa_selection_width(n,shape);t[kStepNBid]=n/4;
    }
    Array<float> source(blocks*stride);
    for(int i=0;i<blocks;++i) std::copy_n(pooled.v.data()+i*dim,dim,source.v.data()+i*stride);
    source.send();
    pooled.send();dead.send();q.send();steps.send();
    CU(cudaMemset(packed.ptr,0x9c,packed.v.size()*2));
    CU(cudaMemset(prefix.ptr,0x9c,prefix.v.size()*2));
    const int pri=capacity-9;
    qsa_pack_bf16(source.ptr,pri+head,packed.ptr,prefix.ptr,0,pri,nullptr,stride,head);
    qsa_pack_bf16(source.ptr,blocks,packed.ptr,prefix.ptr,pri,capacity,nullptr,stride,head);
    packed.sync();prefix.sync();
    for(int i=0;i<blocks*dim;++i) {
        uint32_t w=std::bit_cast<uint32_t>(pooled.v[i]);
        uint16_t ref=(w+32767+((w>>16)&1))>>16;
        assert(packed.v[i]==ref);
        if(i>=head*dim && i<(capacity+head)*dim)assert(prefix.v[i-head*dim]==ref);
    }
    for(int i=0;i<dim;++i)assert(packed.v[blocks*dim+i]==0x9c9c && prefix.v[capacity*dim+i]==0x9c9c);
    auto direct=[&]{assert(qsa_block_scores_bf16(pooled.ptr,dim,dead.ptr,q.ptr,steps.ptr,rows,pitch,shape,a.ptr,nullptr,blocks+1));};
    auto reuse=[&]{assert(qsa_block_scores_bf16(pooled.ptr,dim,dead.ptr,q.ptr,steps.ptr,rows,pitch,shape,b.ptr,nullptr,blocks+1,packed.ptr));};
    auto part=[&]{assert(qsa_block_topk_part(b.ptr,steps.ptr,rows,pitch,cap,shape,ib.ptr,scratch.ptr,room,nullptr,blocks+1));};
    double t0=us(direct,reps), t1=us(reuse,reps), t2=us(part,reps);
    qsa_block_topk(a.ptr,steps.ptr,rows,pitch,cap,shape,ia.ptr,nullptr,blocks+1);
    ia.sync();ib.sync();a.sync();b.sync();
    size_t nsc=0,npos=0;
    for(int r=0;r<rows;++r){
        auto st=steps.v.data()+r*kStepCount;
        int n=st[kStepNBid]+1,w=st[kStepWidth];
        assert(!std::memcmp(a.v.data()+r*pitch,b.v.data()+r*pitch,n*4));
        assert(!std::memcmp(ia.v.data()+r*cap,ib.v.data()+r*cap,w*4));
        nsc+=n;npos+=w;
    }
    std::printf("blocks=%d rows=%d seed=%d scores=%zu IDs=%zu exact old_us=%.2f new_us=%.2f topk_us=%.2f new_TFLOPs=%.2f\n",
            blocks,rows,seed,nsc,npos,t0,t1,t2,nsc*1024/(t1*1.e6));
    std::fflush(stdout);
}
int main(int argc,char**){
    for(int d=0;d<2;++d) {
        CU(cudaSetDevice(d));std::printf("device=%d\n",d);

        score(1499,9,-1,2);score(8227,35,-1,2,1280,2039);score(8633,31,-1,2,128,4096);
        if(argc>1)continue;
        for(int seed:{0,5,9})score(131005,128,seed,9);
        score(65531,256,-1,9,128,8192);
    }
}
