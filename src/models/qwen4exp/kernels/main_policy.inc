// Included inside basalt::kernels. No KV data or key-to-slot binding is moved.
// The device counter, rather than a host step, also works during graph replay.
namespace {
using mainnn::Capacity;
using mainnn::Levels;
constexpr int chunks=Capacity/256;
constexpr int policyPeriod=32, hostWeight=13;
static_assert(Capacity%256==0 && chunks==200 && Levels==64);
__device__ const uint8_t priorityTable[mainnn::Buckets]={
#include "main_table.inc"
};
__device__ __forceinline__ bool due(const PolicyState* s){
    return s && s->rerank;
}
__global__ void clock_policy(const __grid_constant__ ClusterGrid g) {
    auto* s=g.request[blockIdx.x].policy;
    if(s && !threadIdx.x) {
        unsigned t=s->step;
        int n=*g.request[blockIdx.x].count;
        if(n>0)++s->step;
        int period=n>1450?4:n>700?8:policyPeriod;
        s->rerank=n>0 && t>0 && t%period==0;
    }
}
__global__ void classify(const __grid_constant__ ClusterGrid g) {
    const auto& req=g.request[blockIdx.y];
    auto* s=req.policy;
    if(!due(s))return;
    const auto& p=g.pools[blockIdx.y];
    int pos=blockIdx.x*256+threadIdx.x;
    int key=p.slot_key[pos];
    int b=0;
    if(key>=0){
        b=mainnn::priority(s->history[key],key>>16,s->step-1,priorityTable,
                           (key&65535)<req.prefix,hostWeight);
    }
    __shared__ int h[8][Levels];
    int tid=threadIdx.x,lane=tid%32,warp=tid/32;
    h[tid/Levels][tid%Levels]=0;
    h[4+tid/Levels][tid%Levels]=0;
    __syncthreads();
    unsigned group=__match_any_sync(0xffffffff,b);
    int before=__popc(group&((1u<<lane)-1));
    if(!before)h[warp][b]=__popc(group);
    __syncthreads();
    if(tid<Levels){
        int sum=0;
        #pragma unroll
        for(int w=0;w<8;w++){
            int n=h[w][tid];h[w][tid]=sum;sum+=n;
        }
        s->offsets[blockIdx.x][tid]=sum;
    }
    __syncthreads();
    s->ranks[pos]=(b<<8)|(before+h[warp][b]);
}
// One CTA per session. The two warps compute all global bucket offsets.
__global__ void prefix_policy(const __grid_constant__ ClusterGrid g) {
    auto* s=g.request[blockIdx.x].policy;
    if(!due(s))return;
    int bin=threadIdx.x;
    int n=0;
    #pragma unroll 4
    for(int i=0;i<chunks;i++)n+=s->offsets[i][bin];
    int x=n;
    for(int d=1;d<32;d*=2){
        int v=__shfl_up_sync(0xffffffff,x,d);
        if((bin&31)>=d)x+=v;
    }
    __shared__ int lower;
    if(bin==31) lower=x;
    __syncthreads();
    int start=x-n+(bin>=32?lower:0);
    #pragma unroll 4
    for(int i=0;i<chunks;i++){
        int v=s->offsets[i][bin];
        s->offsets[i][bin]=start;start+=v;
    }
}
// Reset descriptor bookkeeping exactly as in an ordered pool seed.
// The mapping key -> physical slot is unchanged, including inactive entries.
__global__ void reorder(const __grid_constant__ ClusterGrid g) {
    auto* s=g.request[blockIdx.y].policy;
    if(!due(s))return;
    const auto& p=g.pools[blockIdx.y];
    int i=blockIdx.x*256+threadIdx.x;
    int key=p.slot_key[i];
    int r=s->ranks[i],pos=s->offsets[blockIdx.x][r>>8]+(r&255);
    p.block_slots[pos]=i;
    if(key>=0)p.directory[key]=make_int2(pos,i);
    if(i<p.num_descriptors){
        p.block_counts[i]=i<chunks?256:0;
        p.order[i]=i;
        if(i<p.num_descriptors-chunks)p.free_blocks[i]=chunks+i;
    }
    if(i<detail::kHeaderSize)p.scratch[i]=0;
    if(i<detail::kCountBuckets)p.scratch[detail::kHeaderSize+p.num_descriptors+i]=-1;
    if(i==0){
        p.control[0]=chunks;p.control[1]=p.num_descriptors-chunks;
        p.control[2]=p.control[3]=0;
    }
}
} // namespace
