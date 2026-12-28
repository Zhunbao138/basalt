// Only the prompt currently being read can lease this window. It is shared
// across all conversations on a rank. SSD writes never depend on its presence.
// Store the native 576-byte NVFP4 row group for each K and V, including scales.
struct PromptTier {
    size_t pitch=0;
    int pages=0;
    uint8_t *buf=nullptr,*mapped=nullptr;
    int rank=-1, layers=0, bands=0, planes=0, sessions=0;
    using P=PromptPages;
    static int number(const char* key,int low,int high) {
        const char* text=std::getenv(key);
        if(!text || !*text)return low;
        char* stop=nullptr;
        long n=strtol(text,&stop,10);
        if(*stop || n<low || n>high) { std::fprintf(stderr,"Invalid %s\n",key);std::exit(2); }
        return int(n);
    }
    PromptLease history;
    uint64_t served=0, stored=0;
    void open(int device,int n,int limit=P::layers) {
        auto* v=std::getenv("BKV_PROMPT_LAYERS");
        if(!v || !*v || (n!=65536 && n!=131072 && n!=262144))return;
        history.capacity=pages=n;
        pitch=size_t(n)*576;
        rank=device;
        char* stop=nullptr;
        long value=strtol(v,&stop,10);
        if(*stop || value<0 || value>10) {std::fprintf(stderr,"Invalid prompt layer count\n");std::exit(2);}
        layers=std::min(int(value),limit);
        planes=layers;
        bands=number("BKV_BANDS",0,P::max_bands);
        if(bands) {
            if (n>65536) { basalt::log::error("basalt","long prompts require a rotating plane"); std::exit(2); }
            sessions=number("BKV_BAND_SLOTS",1,P::slots);
            planes=layers+bands*(sessions-1);
            if(layers!=P::layers || sessions<=1 || planes>P::max_planes) {
                std::fprintf(stderr,"Invalid prompt retention layout\n");std::exit(2);
            }
            if(cudaHostAlloc(&buf,pitch*2*planes,cudaHostAllocMapped)!=cudaSuccess) {
                (void)cudaGetLastError();
                std::fprintf(stderr,"PROMPT_TIER rank=%d fall back to rotating planes\n",rank);
                buf=nullptr;bands=0;planes=layers;
            }
        }
        if(layers && !buf && cudaHostAlloc(&buf,pitch*2*layers,cudaHostAllocMapped)!=cudaSuccess) {
            (void)cudaGetLastError();
            std::fprintf(stderr,"PROMPT_TIER rank=%d fall back to SSD\n",rank);
            layers=0;
        }
        if(buf && cudaHostGetDevicePointer(&mapped,buf,0)!=cudaSuccess) {
            (void)cudaGetLastError();
            mapped=nullptr;
        }
    }
    bool transfer(bool save,int id,int l,const QsaAttnPools& kv,int start,int count,void* stream) {
        if(l<0 || l>=layers || !kv.k_q4 || !kv.v_q4 || start<0 || start>=pages || count<0 || count>pages)return false;
        if(id<0 || id>=P::slots || (bands && id>=sessions))return false;
        int physical=P::plane(id,l,bands);
        if(physical<0 || physical>=planes || (l<bands && start>pages-count))return false;
        for(int side=0;side<2;++side) {
            auto* plane=buf+(physical*2+side)*pitch;
            uint8_t* dev=const_cast<uint8_t*>(side?kv.v_q4:kv.k_q4);
            auto dir=save?cudaMemcpyDeviceToHost:cudaMemcpyHostToDevice;
            for(int i=0;i<count;) {
                int block=(start+i)%pages;
                int n=std::min(count-i,pages-block);
                auto* page=plane+size_t(block)*576;
                if(cudaMemcpyAsync(save?page:dev,save?dev:page,size_t(n)*576,dir,
                               static_cast<cudaStream_t>(stream))!=cudaSuccess)return false;
                i+=n;dev+=size_t(n)*576;
            }
        }
        return true;
    }
    bool append(const void* key,int slot,int l,const QsaAttnPools& kv,int64_t b,int64_t n,void* stream) {
        if(l<0 || l>=layers)return true;
        int off=history.append(key,slot,l,int(b),int(n));
        if(off<0)return true;
        if(!transfer(true,slot,l,kv,l<bands?int(b):off,int(n),stream))return false;
        stored+=n;return true;
    }
    ~PromptTier(){
        if(rank<0)return;
        if(buf)cudaFreeHost(buf);
        std::fprintf(stderr,"PROMPT_TIER rank=%d pinned_mib=%d bands=%d owners=%llu stored=%llu served=%llu\n",
            rank,int(planes*2*pitch>>20),bands,(unsigned long long)history.switches,(unsigned long long)stored,(unsigned long long)served);
    }
};
