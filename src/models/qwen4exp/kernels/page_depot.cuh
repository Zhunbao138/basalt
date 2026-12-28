// L2 victim pages for disk-backed TP. The normal cross-layer LRU remains L1.
// All sessions on a rank compete for these pages. A negative page-table entry
// is a *hint*, not proof of ownership. Check and pin its full tag before use.
// Reset and speculative rollback already invalidate the relevant table rows.
struct PageDepot {
    int count;           // zero while the clean prompt view owns these pages
    PromptPages window;
    int gpu, spans;
    unsigned cursor;
    int* tag;
    uint8_t* base[10];   // dedicated arena, 8 borrowed spans, optional host spill
    int end[10];
    unsigned long long* stats;
};
constexpr int PromptHit=-129;
__device__ __forceinline__ bool in_prompt(const PageDepot* p,int id,int layer,int b,const int* ctl) {
    if(!p || !p->window.mapped || unsigned(id)>=PromptPages::slots)return false;
    const auto& r=p->window.slot[id];
    return b>=(layer<p->window.bands?0:r.first) && b<r.end[layer] && b<ctl[14];
}
constexpr int DepotPin=-2, DepotEmpty=-1, DepotIndex=1024;
enum { DReadGpu, DReadHost, DWriteGpu, DWriteHost, DReuse, DConflict, DStale, DSwap, DCount };

__device__ __forceinline__ int depot_key(int base,int layer,int block) {
    // The largest logical layer has sixteen one-million-token slots.
    return layer * 4194304 + base + block;
}
__device__ __forceinline__ uint8_t* depot_data(const PageDepot* pool,int id) {
    int first=0;
    #pragma unroll
    for(int i=0;i<10;++i) {
        if(id<pool->end[i]) return pool->base[i]+size_t(id-first)*1024;
        first=pool->end[i];
    }
    return nullptr;
}
__device__ __forceinline__ int depot_pin(PageDepot* pool,int table,int key) {
    if(!pool || table>=-2) return -1;
    const unsigned id=unsigned(-3-table);
    if(id>=unsigned(pool->count)) return -1;
    if(atomicCAS(pool->tag+id,key,DepotPin)==key) return int(id);
    atomicAdd(pool->stats+DStale,1ull);
    return -1;
}
__device__ __forceinline__ int depot_claim(PageDepot* pool) {
    if(!pool || pool->count<=0) return -1;
    // A tag stays pinned until the whole CTA has finished loading or
    // overwriting it. Skip a busy frame, never wait on another CTA.
    unsigned id=atomicAdd(&pool->cursor,1u)%unsigned(pool->count);
    int old=atomicExch(pool->tag+id,DepotPin);
    if(old==DepotPin) {
        atomicAdd(pool->stats+DConflict,1ull);
        return -1;
    }
    if(old!=DepotEmpty) atomicAdd(pool->stats+DReuse,1ull);
    return int(id);
}
// One CTA, one L1 slot. The 64 threads exchange only packed 4-bit codes.
// Scales are read from the authoritative, immutable arrays for the new key.
__device__ __forceinline__ void depot_exchange(PageDepot* pool,int id,bool incoming,
        uint8_t* k,uint8_t* v,const uint16_t* ks,const uint16_t* vs,int b,
        int* victim,int victim_key) {
    int t=threadIdx.x;
    if(t<64) {
        auto* frame=reinterpret_cast<uint4*>(depot_data(pool,id));
        int lane=t%32;
        auto* row=reinterpret_cast<uint16_t*>(t<32?k:v)+lane*9;
        uint4 loaded{};
        if(incoming) loaded=frame[t];
        if(victim) {
            uint4 saved;
            #pragma unroll
            for(int x=0;x<8;++x) reinterpret_cast<uint16_t*>(&saved)[x]=row[1+x];
            frame[t]=saved;
        }
        if(incoming) {
            row[0]=(t<32?ks:vs)[b*32+lane];
            #pragma unroll
            for(int x=0;x<8;++x) row[1+x]=reinterpret_cast<const uint16_t*>(&loaded)[x];
        }
        if(victim && id>=pool->gpu) __threadfence_system();
    }
    __syncthreads();
    if(!t) {
        if(incoming) atomicAdd(pool->stats+(id<pool->gpu?DReadGpu:DReadHost),1ull);
        if(victim) {
            if(incoming) atomicAdd(pool->stats+DSwap,1ull);
            atomicAdd(pool->stats+(id<pool->gpu?DWriteGpu:DWriteHost),1ull);
            *victim=-3-id;
        }
        __threadfence();
        atomicExch(pool->tag+id,victim?victim_key:DepotEmpty);
    }
    __syncthreads();
}
