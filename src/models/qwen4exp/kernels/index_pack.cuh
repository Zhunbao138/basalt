// Included in index_filter.cuh. One warp handles up to four successive
// verifier queries in the SAME slot. Share reads, not attention decisions.
// The reduction order for each head is identical to score_seg_run.
constexpr int kHintPack=4;
struct QueryPack {
    float4 q[kHintPack][4];
    int nb[kHintPack];
    int row,count,top,tail;
    __device__ __forceinline__ void load(int first,int size,const float* query,const int* steps,int lane) {
        row=first;count=min(kHintPack,size);top=-1;tail=0;
        #pragma unroll
        for(int i=0;i<kHintPack;++i) {
            const int r=first+min(i,count-1);
            const int* st=steps+r*kStepCount;
            nb[i]=i<count && st[kStepNKv]>st[kStepWidth]?st[kStepNBid]:-1;
            top=max(top,nb[i]);
            if(st[kStepNKv]&3)tail|=1<<i;
            #pragma unroll
            for(int h=0;h<4;++h)q[i][h]=reinterpret_cast<const float4*>(query)[(r*4+h)*32+lane];
        }
    }
    template<bool Refine,bool Mark=false>
    __device__ __forceinline__ void apply(float4 key,const float* dead,int b,int lane,float* scores,
                                          int pitch,unsigned selected=0u,
                                          const float2* cuts=nullptr,int* bins=nullptr) const {
        float x[kHintPack*4];
        #pragma unroll
        for(int i=0;i<kHintPack;++i) {
            float4 k=key;
            if constexpr(!Refine) {
                if(b==nb[i] && b<top)k=reinterpret_cast<const float4*>(dead)[lane];
            }
            #pragma unroll
            for(int h=0;h<4;++h) {
                const float4 v=q[i][h];
                x[i*4+h]=k.x*v.x+k.y*v.y+k.z*v.z+k.w*v.w;
            }
        }
        XorTree<kHintPack*4,16>::run(x,lane);
        const float a=x[0]>0.f?x[0]:0.f;
        const float y=__shfl_down_sync(0xffffffffu,a,2),z=__shfl_down_sync(0xffffffffu,a,4),
                    w=__shfl_down_sync(0xffffffffu,a,6);
        float score=((a+y)+z)+w;
        const int mine=lane/8;
        if(lane%8 || mine>=count)return;
        if constexpr(Refine) {
            if(!(selected&(1u<<mine)))return;
        } else {
            // Select the lane's own endpoint without spilling the array.
            int stop=-1;
            #pragma unroll
            for(int i=0;i<kHintPack;++i)if(mine==i)stop=nb[i];
            if(b>stop)return;
            if(b==stop && (tail&(1<<mine)))score+=1.e9f;
        }
        if constexpr(Mark) {
            // Account for all valid queries sharing the fetched key. The
            // sign mark prevents a second host load for any of them.
            if(score>0 && isfinite(score)) {
                const int bin=pivot_bin(score)-pivot_bin(cuts[row+mine].x)+kExactBins/2;
                atomicAdd(&bins[(row+mine)*kExactBins+min(kExactBins-1,max(0,bin))],1);
            }
        }
        scores[int64_t(row+mine)*pitch+b]=Mark?__uint_as_float(__float_as_uint(score)|0x80000000u):score;
    }
};
template<int Bits>
__device__ __forceinline__ float4 shared_hint(IndexHint h,int b,int lane,const float* pooled,int end,int exact) {
    if(b<h.first || (b>=end && b>=exact))return reinterpret_cast<const float4*>(pooled+int64_t(b)*128)[lane];
    const int j=b-h.first;
    if(b<exact)return reinterpret_cast<const float4*>(h.words)[j*32+lane];
    return load_hint<Bits>(h,j,lane);
}
template<int Bits>
__global__ void __launch_bounds__(128,2) packed_scores(IndexHints hints,QsaSegTable tab,const float* query,
                                   const int* steps,int pitch,float* out,int n) {
    const QsaSeg sg=tab.segs?tab.segs[blockIdx.y]:QsaSeg{0,0,n,0};
    if(sg.slot<0 || sg.len<=0 || sg.first<0 || sg.len>n-sg.first)return;
    const float* pooled=tab.slots?tab.slots[sg.slot].pooled:hints.solo_keys;
    const float* dead=tab.slots?tab.slots[sg.slot].dead:hints.solo_dead;
    const IndexHint h=hints.slot[sg.slot];
    const int lane=threadIdx.x&31;
    for(int j=0;j<sg.len;j+=kHintPack) {
        QueryPack pack;
        pack.load(sg.first+j,sg.len-j,query,steps,lane);
        const int end=*h.end,exact=h.end[2];
        for(int b=blockIdx.x*4+threadIdx.x/32;b<=pack.top;b+=gridDim.x*4) {
            const float4 k=b==pack.top?reinterpret_cast<const float4*>(dead)[lane]:
                                      shared_hint<Bits>(h,b,lane,pooled,end,exact);
            pack.apply<false>(k,dead,b,lane,out,pitch);
        }
    }
}
// Build a union of candidate positions in each group of 32 keys. A key
// crossing PCIe is fetched once per pack. Reuse all valid dots on the
// seed pass, without touching the partial block or a shorter query's tail.
template<RefinePass Pass>
__global__ void __launch_bounds__(128,2) packed_candidates(IndexHints hints,QsaSegTable tab,const float* query,
                                const int* steps,int pitch,float* out,float2* cuts,int n) {
    const QsaSeg sg=tab.segs?tab.segs[blockIdx.y]:QsaSeg{0,0,n,0};
    if(sg.slot<0 || sg.len<=0 || sg.first<0 || sg.len>n-sg.first)return;
    const auto h=hints.slot[sg.slot];
    const int end=*h.end;
    if(end<=h.first)return;
    const float* pooled=tab.slots?tab.slots[sg.slot].pooled:hints.solo_keys;
    const int lane=threadIdx.x&31;
    constexpr bool seed=Pass==RefinePass::seed;
    int loads=0,rescored=0;
    for(int j=0;j<sg.len;j+=kHintPack) {
        QueryPack pack;
        pack.load(sg.first+j,sg.len-j,query,steps,lane);
        const int limit=min(pack.top,end);
        for(int k=h.first+int(blockIdx.x)*128+int(threadIdx.x/32)*32;k<limit;k+=int(gridDim.x)*128) {
            const int b=k+lane;
            unsigned select=0;
            if(b<limit) {
                const float e=seed?0.f:hint_error(h,b-h.first);
                unsigned valid=0;
                #pragma unroll
                for(int i=0;i<kHintPack;++i)if(b<pack.nb[i]) {
                    const float2 cut=cuts[pack.row+i];
                    float& sc=out[int64_t(pack.row+i)*pitch+b];
                    if constexpr(seed) {
                        valid|=1u<<i;
                        if(cut.x>0 && sc>=cut.x)select|=1u<<i;
                    } else {
                        if constexpr(Pass==RefinePass::finish) {
                            if(__float_as_uint(sc)>>31) {
                                sc=fabsf(sc);
                                continue;
                            }
                        }
                        const float delta=e*cut.y+1.e-4f,up=sc+delta;
                        if(!(up<cut.x) || !isfinite(up))select|=1u<<i;
                        else sc=0.f;
                    }
                }
                if constexpr(seed)select=select?valid:0u;
            }
            unsigned mask=__ballot_sync(0xffffffffu,select!=0);
            loads+=__popc(mask);
            while(mask) {
                const int bit=__ffs(mask)-1;
                mask&=mask-1;
                const unsigned keep=__shfl_sync(0xffffffffu,select,bit);
                rescored+=__popc(keep);
                const auto key=reinterpret_cast<const float4*>(pooled+int64_t(k+bit)*128)[lane];
                pack.apply<true,seed>(key,nullptr,k+bit,lane,out,pitch,keep,cuts,
                                      reinterpret_cast<int*>(cuts+n));
            }
        }
    }
    if(!lane && loads) {
        atomicAdd(filter_stats+2,(unsigned long long)rescored);
        atomicAdd(filter_stats+6,(unsigned long long)loads);
    }
}
