// All nonblocking streams are quiescent when these bindings change. The
// descriptor address is stable across captured graphs, only the spans move.
struct DepotOwner {
    PageDepot* d{};
    PromptPages::Pair* map{};
    unsigned long long* stats{};
    int* tags{};
    uint8_t *arena{},*host{},*mapped{};
    size_t tags_n=0, gpu_mib=0, host_mib=0;
    int rank=-1;
    bool allocated=false;
    const void* owner{};
    static int knob(const char* name,int initial,int low,int high) {
        const char* v=std::getenv(name);
        if(!v || !*v) return initial;
        char* tail=nullptr;
        long n=strtol(v,&tail,10);
        if(*tail || n<low || n>high) {std::fprintf(stderr,"Invalid %s\n",name);std::exit(2);}
        return int(n);
    }
    void open(int dev) {
        if(!knob("BKV_DEPOT",0,0,1))return;
        if(knob("MISS_WORKSPACE",0,0,2) || knob("V2_PAGES",0,0,32) || knob("NN_HOT",0,0,8)) {
            std::fprintf(stderr,"Page depot requires the demand-only GPU reader\n"); std::exit(2);
        }
        rank=dev;
        mf_ok(cudaMalloc(&d,sizeof(PageDepot)),"allocate page depot");
        mf_ok(cudaMemset(d,0,sizeof(PageDepot)),"disable page depot");
        mf_ok(cudaMalloc(&stats,DCount*8),"allocate page counters");
        mf_ok(cudaMemset(stats,0,DCount*8),"zero page counters");
    }
    void detach() {
        if(!d || !owner)return;
        mf_ok(cudaDeviceSynchronize(),"drain users of prefill workspace");
        mf_ok(cudaMemset(d,0,sizeof(PageDepot)),"unmap page depot");
        mf_ok(cudaStreamSynchronize(nullptr),"unmap borrowed spans");
        owner=nullptr;
    }
    bool attach(const void* borrower,uint8_t** ptr,const size_t* sizes,cudaStream_t cs,
                const void* key,int slot,int* const* ctl) {
        if(!d)return true;
        if(owner || !borrower)return false;
        size_t free=0,total=0;
        mf_ok(cudaMemGetInfo(&free,&total),"measure spare GPU pages");
        const int mode=knob("BKV_SNAPSHOT",0,0,2);
        PageDepot cfg{};
        const uint8_t* src=nullptr;
        if(mode && !prompt_view(key,src,cfg.window))return true;
        if(!allocated) {
            // Allow for late batch graph captures and desktop use. Do not
            // reserve space until after weights, slots and runtime are live.
            int keep=knob("BKV_KEEP_MIB",512,256,8192);
            int limit=mode==1?0:knob("BKV_EXTRA_MIB",768,0,2048);
            if(mode==2) {
                // The rotating snapshot is bounded. Count only whole K+V groups
                // in each lent span. A larger arena would never see any reads.
                constexpr size_t group_bytes=PromptPages::group*1152;
                size_t needed=size_t(cfg.window.planes)*cfg.window.chunks;
                if(knob("BKV_BORROW",1,0,1))for(int i=0;i<8 && needed;++i)
                    if(ptr[i])needed-=std::min(needed,(sizes[i]/1024*1024)/group_bytes);
                const size_t blocks=(needed*group_bytes+(16u<<20)-1)/(16u<<20);
                limit=std::min(limit,int(blocks*16));
            }
            int avail=std::max(0,int(free>>20)-keep-16);
            gpu_mib=size_t(std::min(limit,avail)/16)*16;
            for(;gpu_mib;gpu_mib/=2) {
                auto e=cudaMalloc(&arena,gpu_mib<<20);
                if(e==cudaSuccess)break;
                if(e!=cudaErrorMemoryAllocation)mf_ok(e,"allocate extra GPU pages");
                (void)cudaGetLastError();
            }
            host_mib=mode ? 0 : knob("BKV_HOST_MIB",0,0,1024);
            if(host_mib) {
                mf_ok(cudaHostAlloc(&host,host_mib<<20,cudaHostAllocMapped),"reserve pinned victim pages");
                mf_ok(cudaHostGetDevicePointer(&mapped,host,0),"map pinned victim pages");
            }
            allocated=true;
        }
        auto add=[&](uint8_t* p,size_t bytes){
            if(!p || bytes<1024)return true;
            if(reinterpret_cast<uintptr_t>(p)%16 || bytes>(4ull<<30) || cfg.spans>=10)return false;
            size_t n=bytes/1024;
            if(n+cfg.count>4u*1024*1024)return false;
            for(int j=0;j<cfg.spans;++j) {
                size_t other=cfg.end[j]-(j?cfg.end[j-1]:0);
                auto a=reinterpret_cast<uintptr_t>(p),b=reinterpret_cast<uintptr_t>(cfg.base[j]);
                if(a<b+1024*other && b<a+1024*n)return false;
            }
            cfg.count+=int(n);
            cfg.base[cfg.spans]=p;
            cfg.end[cfg.spans++]=cfg.count;
            return true;
        };
        if(!add(arena,gpu_mib<<20))return false;
        if(knob("BKV_BORROW",1,0,1))for(int i=0;i<8;++i)if(!add(ptr[i],sizes[i]))return false;
        cfg.gpu=cfg.count;
        if(mode) {
            using P=PromptPages;
            const int planes=cfg.window.planes,bands=cfg.window.bands;
            if(planes<1 || planes>P::max_planes || bands<0 || bands>P::max_bands ||
               (bands && (planes<P::layers || (planes-P::layers)%bands)))return false;
            const int steps=planes*cfg.window.chunks;
            constexpr size_t slice=P::group*576;
            auto lookup=std::make_unique<P::Pair[]>(steps);
            auto used=std::make_unique<unsigned char[]>(steps);
            int active=0;
            size_t loaded=0,covered=0;
            for(int i=0;i<P::slots;++i) {
                const auto& r=cfg.window.slot[i];
                bool any=false;
                for(int l=0;l<Layers;++l) {
                    if(r.first<0 || r.end[l]>cfg.window.pages)return false;
                    const int start=l<bands?0:r.first;
                    if(r.end[l]<=start)continue;
                    const int plane=P::plane(i,l,bands);
                    if(plane>=planes)return false;
                    any=true;
                    for(int b=start;b<r.end[l];) {
                        int physical=l<bands?b:(r.start+b)&(cfg.window.pages-1);
                        int n=std::min(r.end[l]-b,P::group-physical%P::group);
                        auto& share=used[plane*cfg.window.chunks+physical/P::group];
                        if(share+n>P::group)return false;
                        share+=n;
                        b+=n;covered+=size_t(n)*1152;
                    }
                }
                active+=any;
            }
            // Each placement is a 256-token group. DMA adjacent groups
            // together, preserving both K and V on the same storage tier.
            int span=0;size_t pos=0;
            const int order[]={0,1,7,2,8,5,9,6,3,4};
            int priority[P::max_planes],count=0;
            for(int layer:order) {
                if(layer>=planes)continue;
                priority[count++]=layer;
                if(layer<bands)for(int i=P::layers+layer;i<planes;i+=bands)priority[count++]=i;
            }
            if(count!=planes)return false;
            if(mode==2)for(int index=0;index<count;++index)for(int b=0;b<cfg.window.chunks;) {
                const int l=priority[index];
                int off=l*cfg.window.chunks+b;
                if(!used[off]){++b;continue;}
                size_t fit=0;
                while(span<cfg.spans) {
                    const size_t bytes=size_t(cfg.end[span]-(span?cfg.end[span-1]:0))*1024;
                    fit=(bytes-pos)/(2*slice);
                    if(fit)break;
                    ++span;pos=0;
                }
                if(!fit)break;
                int n=1;
                while(b+n<cfg.window.chunks && size_t(n)<fit && used[off+n])++n;
                auto* k=cfg.base[span]+pos;
                auto* v=k+n*slice;
                const auto* h=src+size_t(2*l*cfg.window.chunks+b)*slice;
                mf_ok(cudaMemcpyAsync(k,h,n*slice,cudaMemcpyHostToDevice,cs),"promote key pages");
                mf_ok(cudaMemcpyAsync(v,h+size_t(cfg.window.chunks)*slice,n*slice,cudaMemcpyHostToDevice,cs),"promote value pages");
                for(int j=0;j<n;++j) {
                    lookup[off+j]={k+j*slice,v+j*slice};
                    loaded+=size_t(used[off+j])*1152;
                }
                b+=n;pos+=2*n*slice;
            }
            const auto& binding=cfg.window.slot[slot];
            for(int l=0;l<Layers;++l) {
                if(!ctl[l])return false;
                mf_ok(cudaMemcpyAsync(ctl[l]+14,&binding.end[l],sizeof(int),cudaMemcpyHostToDevice,cs),"bind prompt prefix");
            }
            if(!map)mf_ok(cudaMalloc(&map,sizeof(P::Pair)*P::max_planes*cfg.window.chunks),"allocate page locations");
            mf_ok(cudaMemcpyAsync(map,lookup.get(),sizeof(P::Pair)*steps,cudaMemcpyHostToDevice,cs),"copy page locations");
            cfg.stats=stats;cfg.window.gpu=map;
            cfg.count=0;
            mf_ok(cudaMemcpyAsync(d,&cfg,sizeof(cfg),cudaMemcpyHostToDevice,cs),"bind clean pages");
            mf_ok(cudaStreamSynchronize(cs),"arm clean pages");
            owner=borrower;
            std::fprintf(stderr,"PROMPT_VIEW rank=%d slot=%d free_mib=%zu extra_mib=%zu borrow_mib=%zu gpu_bytes=%zu total_bytes=%zu sessions=%d bands=%d\n",
                rank,slot,free>>20,gpu_mib,size_t(cfg.gpu)/1024-gpu_mib,loaded,covered,active,bands);
            return true;
        }
        if(!add(mapped,host_mib<<20))return false;
        if(!cfg.count)return true;
        if(size_t(cfg.count)>tags_n) {
            if(tags)mf_ok(cudaFree(tags),"release old page tags");
            tags_n=cfg.count;
            mf_ok(cudaMalloc(&tags,tags_n*sizeof(int)),"allocate page tags");
        }
        cfg.tag=tags; cfg.stats=stats;
        mf_ok(cudaMemsetAsync(tags,0xff,tags_n*sizeof(int),cs),"discard stale page tags");
        mf_ok(cudaMemcpyAsync(d,&cfg,sizeof(cfg),cudaMemcpyHostToDevice,cs),"bind page depot");
        mf_ok(cudaStreamSynchronize(cs),"arm page depot");
        owner=borrower;
        std::fprintf(stderr,"PAGE_DEPOT rank=%d free_mib=%zu extra_mib=%zu borrowed_pages=%zu pinned_mib=%zu total=%d\n",
            rank,free>>20,gpu_mib,size_t(cfg.gpu)-gpu_mib*1024,host_mib,cfg.count);
        return true;
    }
    ~DepotOwner(){
        if(!d)return;
        unsigned long long a[DCount]{};
        mf_ok(cudaMemcpy(a,stats,sizeof(a),cudaMemcpyDeviceToHost),"final page counters");
        std::fprintf(stderr,"DEPOT_STATS rank=%d gpu=%llu host=%llu saved_gpu=%llu saved_host=%llu recycled=%llu busy=%llu stale=%llu swaps=%llu\n",
            rank,a[0],a[1],a[2],a[3],a[4],a[5],a[6],a[7]);
        if(tags)cudaFree(tags);
        if(map)cudaFree(map);
        if(arena)cudaFree(arena);
        if(host)cudaFreeHost(host);
        cudaFree(d);cudaFree(stats);
    }
};
