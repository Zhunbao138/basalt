    // A separate CUDA stream prefetches the next layer. Its completion
    // event orders the first consumer. Later waves are ordered in the main
    // stream so that an in-flight unpack cannot be overwritten.
    GpuRing bulk{};
    int rank=-1,window=Window;
    cudaStream_t io_stream=nullptr;
    cudaEvent_t event=nullptr;
    long long bulk_ops=0;
    static void cu(cudaError_t rc,const char* what){
        if(rc!=cudaSuccess){
            std::fprintf(stderr,"bulk %s: %s\n",what,cudaGetErrorString(rc));std::exit(2);
        }
    }
    void init_bulk(int mib){
        if(mib<1||mib>64||(mib&(mib-1)))std::abort();
        cu(cudaGetDevice(&rank),"device");
        std::string err;
        window=mib*1024;
        if(!v2_start_bulk(bulk,fd,rank,window,err,key)){
            std::fprintf(stderr,"bulk ring refused: %s\n",err.c_str());std::exit(2);
        }
        cu(cudaStreamCreateWithFlags(&io_stream,cudaStreamNonBlocking),"io stream");
        cu(cudaEventCreateWithFlags(&event,cudaEventDisableTiming),"event");
        gpu=bulk.data;prepare_slices();
    }
    bool status(cudaStream_t stream) {
        int rc=-1;
        cu(cudaMemcpyAsync(&rc,bulk.error,sizeof(rc),cudaMemcpyDeviceToHost,stream),"read status");
        cu(cudaStreamSynchronize(stream),"wait for status");
        if(rc)std::fprintf(stderr,"BULK_IO_ERROR rank=%d status=%d\n",rank,rc);
        return rc==0;
    }
    void fetch(int l,int start,int n,cudaStream_t s) {
        if(l<0 || l>=10 || start<0 || n<=0 || n>window || start>layer_pages-n)std::abort();
        v2_bulk_read(bulk,l,page_base+start,n,s);
        read+=n;bulk_ops+=(n+127)/128;
    }
    // Slot groups only share storage within this one rank. The old DMA
    // contents may be overwritten only after the previous unpack has retired.
    int slices=0;
    int* phase_status=nullptr;
    std::array<cudaEvent_t,8> filled{},retired{};
    void prepare_slices(){
        auto* n=std::getenv("KV_SLICES");
        slices=n?std::atoi(n):0;
        if(!slices)return;
        if((slices!=2 && slices!=4 && slices!=8) || window%(128*slices))std::abort();
        cu(cudaMalloc(&phase_status,sizeof(int)*slices),"allocate slot statuses");
        for(int j=0;j<slices;++j){
            cu(cudaEventCreateWithFlags(&filled[j],cudaEventDisableTiming),"filled event");
            cu(cudaEventCreateWithFlags(&retired[j],cudaEventDisableTiming),"retired event");
        }
    }
    void close_slices(){
        for(int j=0;j<slices;++j){
            cu(cudaEventDestroy(filled[j]),"release fill signal");
            cu(cudaEventDestroy(retired[j]),"release retirement signal");
        }
        if(phase_status)cu(cudaFree(phase_status),"release slot statuses");
    }
    bool piped(int l,int blocks,const uint16_t* k,const uint16_t* v,const QsaAttnPools& stage,
               cudaStream_t stream,std::string& err,const uint16_t* dk,const uint16_t* dv) {
        int begin=0;
        const int prefix=std::min(blocks,window);
        bool pre=(layer==l && first==0 && count==prefix && k==ks && v==vs);
        if(pre) {
            auto rc=cudaEventQuery(event);
            if(rc==cudaErrorNotReady)++late;
            else cu(rc,"check prefix");
            cu(cudaStreamWaitEvent(stream,event,0),"prefetch event");
            v2_bulk_unpack(bulk,stage,0,prefix,dk,dv,stream);
            begin=prefix;layer=-1;consumed+=prefix;
            // The entire window belongs to the current unpack until it
            // retires. Later subranges can recycle independently.
            cu(cudaEventRecord(retired[0],stream),"prefix release");
            cu(cudaStreamWaitEvent(io_stream,retired[0],0),"prefix guard");
        } else if(layer>=0)discard();
        const int per=window/slices;
        for(int off=begin,wave=0;off<blocks;off+=per,++wave) {
            const int slot=wave%slices,n=std::min(blocks-off,per);
            if(wave>=slices)
                cu(cudaStreamWaitEvent(io_stream,retired[slot],0),"slot guard");
            GpuRing view=bulk;
            view.data+=size_t(slot)*per*1024;
            view.user_data_base+=uint64_t(slot)*per*1024;
            view.payload_pages=per;
            if(l<0||l>=10||off<0||n<=0||off>layer_pages-n)std::abort();
            v2_bulk_read(view,l,page_base+off,n,io_stream);
            read+=n;bulk_ops+=(n+127)/128;
            // The producer may start the next range immediately. Freeze
            // this completion's status before publishing to the consumer.
            cu(cudaMemcpyAsync(phase_status+slot,view.error,sizeof(int),
                               cudaMemcpyDeviceToDevice,io_stream),"snapshot CQ");
            cu(cudaEventRecord(filled[slot],io_stream),"ready event");
            cu(cudaStreamWaitEvent(stream,filled[slot],0),"wait ready");
            view.error=phase_status+slot;
            v2_bulk_unpack(view,stage,off,n,dk,dv,stream);
            cu(cudaEventRecord(retired[slot],stream),"retire slot");
        }
        if(!status(stream)){err="GPU pipeline rejected an incomplete read";return false;}
        return true;
    }

    bool restore(int l,int blocks,const uint16_t* k,const uint16_t* v,const QsaAttnPools& stage,
                 cudaStream_t stream,std::string& err) {
        if(l<0 || l>=10 || !k || !v || blocks<=0 || blocks>262144){
            err="wrong GPU bulk read range";return false;
        }
        uint16_t *dk=nullptr,*dv=nullptr;
        cu(cudaHostGetDevicePointer(&dk,const_cast<uint16_t*>(k),0),"mapped K scale");
        cu(cudaHostGetDevicePointer(&dv,const_cast<uint16_t*>(v),0),"mapped V scale");
        if(slices)return piped(l,blocks,k,v,stage,stream,err,dk,dv);
        for(int off=0;off<blocks;off+=window) {
            int n=std::min(blocks-off,window);
            if(layer==l && first==off && count==n && k==ks && v==vs){
                auto rc=cudaEventQuery(event);
                if(rc==cudaErrorNotReady)++late;
                else cu(rc,"probe prefetch");
                cu(cudaStreamWaitEvent(stream,event,0),"prefetched data");
                layer=-1;consumed+=n;
            }else{
                if(layer>=0)discard();
                fetch(l,off,n,stream);
            }
            v2_bulk_unpack(bulk,stage,off,n,dk,dv,stream);
        }
        if(!status(stream)){err="incomplete GPU bulk read";return false;}
        return true;
    }
