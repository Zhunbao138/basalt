// Batch exact reads across all sessions that share a rank. Each queue has
// one CTA owner. The host never needs a readback of the device miss counts.
namespace {
struct FlashJob {
    PageBatch* q;
    Counter* stats;
    const uint16_t *ks, *vs;
    KvDiskDoorbell* door;
    const volatile int64_t* flushed;
    Views views;
    const bool* miss;
    const int* evicted;
    int lane;
    __device__ KvDiskDev disk() const {
        KvDiskDev d{};
        d.doorbell=door;
        d.flushed_blocks=flushed;
        return d;
    }
};
struct FlashGrid {
    QsaSegTable seg;
    FlashJob job[16];
    GpuRing ring[3];
    Counter* abort_word;
    int count, lanes, layer, limit;
};

// Submit only cold, stable blocks. One CTA owns each rank-local lane.
// The completed payload stays private until the exact selection arrives.
__global__ void __launch_bounds__(RT)
flash_speculate(const __grid_constant__ FlashGrid g,int budget) {
    const int t=threadIdx.x,lane=blockIdx.x;
    auto* work=g.job[lane].q;
    auto r=g.ring[lane];
    __shared__ int issued;
    if(!t) {
        issued=0;
        for(int j=lane;j<g.count;j+=g.lanes) {
            const auto& a=g.job[j];
            auto* q=a.q;
            const auto& m=g.seg.slots[j].map;
            q->ahead_count=0;
            ++a.stats[29];
            auto& pf=q->early;
            if (pf.position<0) continue;
            const int l=g.layer;
            if (pf.position<=pf.previous[l] || pf.position-pf.start[l]>=1024) {
                pf.sent[l]=pf.hits[l]=0;
                pf.start[l]=pf.position;
            }
            pf.previous[l]=pf.position;
            const int count=min(64,pf.ctl[kKvDiskPfMaxRows]);
            const int fl=int(*a.flushed);
            for(int i=0;i<count && q->ahead_count<budget;++i) {
                const int b=pf.ids[i]+pf.base;
                if (b<q->keep || b>=fl || b>=m.n_blocks || m.page_table[b]!=-1 ||
                    in_prompt(q->depot,q->slot,g.layer,b,m.ctl)) continue;
                q->ahead_ids[q->ahead_count++]=b;
                work->off[issued++]=(uint64_t(g.layer)*(r.capacity/10240)+q->page_base+b)*1024;
            }
            a.stats[9]+=q->ahead_count;
            pf.sent[l]+=q->ahead_count;
        }
    }
    __syncthreads();
    if (issued && gpu_ring_issue(r,work->off,issued)) v2_fail(g.job[lane].disk(),g.abort_word,g.job[lane].stats);
}

__global__ void __launch_bounds__(RT)
flash_drain(const __grid_constant__ FlashGrid g) {
    const int lane=blockIdx.x;
    const auto& lead=g.job[lane];
    auto r=g.ring[lane];
    int total=0;
    for(int j=lane;j<g.count;j+=g.lanes) total+=g.job[j].q->ahead_count;
    if(!total)return;
    const auto begin=disk_gtimer_ns();
    if(gpu_ring_finish(r)) {
        v2_fail(lead.disk(),g.abort_word,lead.stats);
        return;
    }
    if(!threadIdx.x) lead.stats[12]+=disk_gtimer_ns()-begin;
    int first=0;
    for(int j=lane;j<g.count;j+=g.lanes) {
        auto* q=g.job[j].q;
        for(int i=threadIdx.x;i<q->ahead_count*64;i+=blockDim.x)
            reinterpret_cast<uint4*>(q->saved)[i]=reinterpret_cast<const uint4*>(r.data)[first*64+i];
        first+=q->ahead_count;
    }
}


__global__ void __launch_bounds__(RT) flash_collect(const __grid_constant__ FlashGrid g,
        const int* ids,const int* steps,int cap) {
    const int slot=blockIdx.x, t=threadIdx.x;
    const auto& a=g.job[slot];
    const auto m=g.seg.slots[slot].map;
    auto* q=a.q;
    mf_collect_part(m,ids,steps,0,cap,4,g.limit,g.layer,q,a.disk(),g.seg,slot);
    __syncthreads();
    const int n=m.ctl[10], end=q->watermark;
    if (__syncthreads_or(n<0 || n>MaxSel || m.ctl[3] || q->failed || end<0 || end>m.n_blocks)) {
        if (!t) q->reads=q->expected=0;
        v2_fail(a.disk(),g.abort_word,a.stats);
        return;
    }
    __shared__ int sums[32];
    int total=0, misses=0, reuse=0;
    for(int i=t, base=0;base<n;i+=RT,base+=RT) {
        const bool fault=i<n && m.slot_block[i]<0;
        const int b=fault?m.slot_stamp[i]-g.layer*int(m.n_blocks):0;
        const bool stable=fault && b<end;
        const bool prompt=stable && in_prompt(q->depot,q->slot,g.layer,b,m.ctl);
        const bool local=prompt || (stable && b<q->keep);
        int early=-1;
        if(stable && !local)
            for(int k=0;k<q->ahead_count;++k) if(q->ahead_ids[k]==b) early=k;
        if (early>=0) {
            atomicAdd(a.stats+10,1ULL);
            atomicAdd(q->early.hits+g.layer,1);
        }
        const bool io=stable && !local && early<0;
        int pages;
        const int off=block_scan(int(io),sums,pages);
        if (io) q->read_index[total+off]=i;
        if (i<n) q->index[i]=!fault || io ? -2 : early>=0 ? -64-early : prompt ? PromptHit : local ? -128 : -1;
        total+=pages;
        misses+=__syncthreads_count(fault);
        reuse+=__syncthreads_count(local);
    }
    if (!t) {
        q->ahead_count=0;
        q->reads=total;
        q->expected=misses;
        q->slow=0;
        q->pagecut=RT;
        a.stats[8]+=total;
        a.stats[13]+=misses-total-reuse;
        a.stats[23]+=reuse;
    }
}

// Queue one window of compact misses. Consecutive pages may form a single
// request, but never across sessions or a 32-page boundary.
__device__ __forceinline__ void issue_window(const FlashGrid& g,int first) {
    const int lane=blockIdx.x,t=threadIdx.x;
    const auto& lead=g.job[lane];
    auto* work=lead.q;
    auto r=g.ring[lane];
    int base=0, owner=-1, i=0, b=-1;
    const int target=first+t;
    for (int j=lane;j<g.count;j+=g.lanes) {
        auto* q=g.job[j].q;
        const int n=q->reads;
        if (target>=base && target<base+n) {
            owner=j;
            i=q->read_index[target-base];
            const auto& m=g.seg.slots[j].map;
            b=m.slot_stamp[i]-g.layer*int(m.n_blocks);
        }
        base+=n;
    }
    if (!t) {
        work->lane_pages=base;
        if (!first && base) {
            ++lead.stats[26];
            lead.stats[27]=max(lead.stats[27],static_cast<Counter>(base));
        }
    }
    if (first>=base) return;
    const int prev=__shfl_up_sync(0xffffffffu,b,1);
    const int prev_job=__shfl_up_sync(0xffffffffu,owner,1);
    const bool start=owner>=0 && (!(t&31) || prev_job!=owner || prev+1!=b);
    __shared__ int sums[32];
    int ops;
    const int op=block_scan(start,sums,ops);
    if (owner>=0) {
        auto* q=g.job[owner].q;
        if (base<=RT) q->index[i]=t;
        if (start) {
            work->pos[op]=t;
            work->off[op]=(uint64_t(g.layer)*(r.capacity/10240)+q->page_base+b)*1024;
            atomicAdd(g.job[owner].stats+15,1ULL);
        }
    }
    if (!t) {
        work->pos[ops]=min(RT,base-first);
        work->begin=disk_gtimer_ns();
    }
    __syncthreads();
    if (gpu_ring_issue(r,work->off,ops,work->pos)) v2_fail(lead.disk(),g.abort_word,lead.stats);
}

__global__ void __launch_bounds__(RT) flash_issue(const __grid_constant__ FlashGrid g) {
    issue_window(g,0);
}

__global__ void __launch_bounds__(RT) flash_publish(const __grid_constant__ FlashGrid g) {
    const int slot=blockIdx.x;
    const auto& a=g.job[slot];
    const auto m=g.seg.slots[slot].map;
    mf_publish_part(m,a.views,g.layer,a.q,a.miss,a.evicted,a.stats,false,nullptr,true,false);
    __syncthreads();
    if (!threadIdx.x && (m.ctl[3] || m.ctl[2]!=a.q->expected || a.door->failed))
        v2_fail(a.disk(),g.abort_word,a.stats);
}

__global__ void __launch_bounds__(RT) flash_complete(const __grid_constant__ FlashGrid g) {
    const int lane=blockIdx.x,t=threadIdx.x;
    const auto& lead=g.job[lane];
    const auto r=g.ring[lane];
    auto* work=lead.q;
    const int pages=work->lane_pages;
    for(int first=0;first<pages;first+=RT) {
        if (first) {
            issue_window(g,first);
            __syncthreads();
        }
        const auto start=disk_gtimer_ns();
        if (!t && !first && gpu_ring_detail::acquire32(r.cq_tail)-*r.cursor==*r.count)
            ++lead.stats[28];
        if (gpu_ring_finish(r,work->pos)) {
            v2_fail(lead.disk(),g.abort_word,lead.stats);
            return;
        }
        if (!t) {
            auto now=disk_gtimer_ns();
            lead.stats[11]+=now-start;
            lead.stats[16]+=now-work->begin;
        }
        if (pages<=RT) return;
        // A cold burst may exceed a fixed buffer. Drain it directly into
        // final LRU slots before reusing that buffer. No shared host staging.
        if (!t) ++lead.stats[20];
        int base=0;
        for (int j=lane;j<g.count;j+=g.lanes) {
            const auto& a=g.job[j];
            const auto& s=g.seg.slots[j];
            const int end=base+a.q->reads;
            for(int k=max(base,first)+t/32;k<min(end,first+RT);k+=RT/32) {
                const int idx=a.q->read_index[k-base];
                const int b=s.map.slot_stamp[idx]-g.layer*int(s.map.n_blocks);
                auto* src=r.data+(k-first)*1024;
                v2_move(s.pools(),s.map.slot_ref[idx],src,src+512,a.ks+b*32,a.vs+b*32,t&31,32);
            }
            base=end;
        }
        __syncthreads();
    }
}

__global__ void flash_scatter(const __grid_constant__ FlashGrid g) {
    const int slot=blockIdx.y;
    const auto& a=g.job[slot];
    const auto& s=g.seg.slots[slot];
    v4_scatter_part(s.map,s.pools(),s.host,g.ring[a.lane],{},a.q,a.ks,a.vs,a.stats,g.layer,nullptr,a.views);
}
} // namespace

static bool flash_grid(const KvStreamMap* maps,const KvDiskDev* disk,int count,int layer,
        QsaSegTable seg,FlashGrid& g,MfState* state) {
    g.seg=seg;
    g.count=count;
    g.layer=layer;
    g.abort_word=wait_abort_device_word();
    for(int j=0;j<count;++j) {
        auto cur=state[j]=mf_find(maps[j]);
        const auto& p=*cur.pool;
        if (!j) {
            g.lanes=std::min(count,p.io->lanes);
        }
        if(p.io!=state[0].pool->io || p.disk_slot!=j || !p.ring.data || p.budget || p.split_at ||
           p.mirror[layer] || p.idx || cur.layer!=layer || p.door!=disk[j].doorbell ||
           disk[j].half_code_bytes!=512 || disk[j].half_scale_bytes!=64 ||
           maps[j].n_slots!=maps[0].n_slots || !p.mapped[layer][0]) return false;
        if(j<g.lanes) g.ring[j]=p.ring;
        g.job[j]={p.q,cur.counts,p.mapped[layer][0],p.mapped[layer][1],disk[j].doorbell,
                  disk[j].flushed_blocks,p.views,p.miss,p.evicted,j%g.lanes};
    }
    return true;
}

void tp_read_early(const KvStreamMap* maps,const KvDiskDev* disk,const IndexHints& hints,int count,int layer,
                   QsaSegTable seg,const float* query,const int* steps,int budget,void* stream) {
    if (budget<1 || budget>8 || count!=12 || layer<0 || layer>=10) return;
    TpPredict p{};
    p.layer=layer;
    p.seg=seg;
    p.hints=hints;
    FlashGrid g{};
    MfState state[16];
    if(!flash_grid(maps,disk,count,layer,seg,g,state))return;
    for (int j=0;j<count;++j) {
        const auto& h=hints.slot[j];
        const auto& pool=*state[j].pool;
        if (h.bits!=8 || !h.words || !h.end || !h.scale_error || h.capacity!=65536 ||
            !disk[j].flushed_blocks || pool.blocks!=h.capacity || maps[j].n_slots!=5120 ||
            pool.prefix<0 || pool.prefix>=h.capacity) return;
        p.candidates[j]=&g.job[j].q->early;
        p.first[j]=pool.prefix;
        p.flushed[j]=disk[j].flushed_blocks;
    }
    tp_select_early(p,count,query,steps,12,stream);
    flash_speculate<<<g.lanes,RT,0,static_cast<cudaStream_t>(stream)>>>(g,budget);
}


bool flash_batch(const KvStreamMap* maps,const KvDiskDev* disk,int count,int layer,
        const int* ids,const int* steps,int cap,const QsaShapes& s,void* stream,QsaSegTable seg) {
    if(count<2 || count>16 || s.page_size!=4 || seg.n_rows<=0) return false;
    // A mutable victim depot must pin entries before they are read.
    // The batch path only consumes the immutable snapshot or RAM prefix.
    if (DepotOwner::knob("BKV_DEPOT",0,0,1) && !DepotOwner::knob("BKV_SNAPSHOT",0,0,2))
        return false;
    auto cs=static_cast<cudaStream_t>(stream);
    FlashGrid g{};
    MfState state[16];
    if(!flash_grid(maps,disk,count,layer,seg,g,state)) return false;
    g.limit=int(std::min<int64_t>(maps[0].n_slots,kv_stream_window_blocks(s,std::min(16,seg.n_rows))));
    if (std::getenv("BKV_PF_LIMIT")) flash_drain<<<g.lanes,RT,0,cs>>>(g);
    flash_collect<<<count,RT,0,cs>>>(g,ids,steps,cap);
    flash_issue<<<g.lanes,RT,0,cs>>>(g);
    ClusterRequest request[16]{};
    for (int j=0;j<count;++j) {
        request[j]={state[j].lru,maps[j].slot_stamp,maps[j].ctl+10,maps[j].slot_ref,
                    state[j].miss,state[j].pool->evicted,
                    state[j].pool->policy,state[j].pool->prefix,layer};
    }
    mf_ok(access_clusters(request,count,g.limit,cs),"clustered LRU");
    flash_publish<<<count,RT,0,cs>>>(g);
    flash_complete<<<g.lanes,RT,0,cs>>>(g);
    flash_scatter<<<dim3(48,count),128,0,cs>>>(g);
    check("batched NVFP4 reads");
    return true;
}
