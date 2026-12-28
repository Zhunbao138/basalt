// Called outside graph capture from the existing synchronous flush boundary.
// Bulk payload is packed directly into the writer's single fixed buffer.
// The host still owns scale publication and the committed watermark.
static bool protected_writer(const void* key,GpuRing& w,std::string& err) {
    int dev=-1;
    if(cudaGetDevice(&dev)!=cudaSuccess){ err="no active CUDA device";return false; }
    std::lock_guard<std::mutex> lk(mf_lock);
    auto p=v2_pools.find(key);
    if(p==v2_pools.end() || p->second.device!=dev || !p->second.writer.data) {
        err="missing protected write queue for rank "+std::to_string(dev); return false;
    }
    w=p->second.writer;
    return true;
}
static bool wait_commit(GpuRing w,cudaStream_t stream,std::string& err) {
    int status=-EIO;
    cudaError_t rc=cudaGetLastError();
    if(rc==cudaSuccess)rc=cudaMemcpyAsync(&status,w.error,sizeof(status),cudaMemcpyDeviceToHost,stream);
    const cudaError_t sync=cudaStreamSynchronize(stream);
    if(rc==cudaSuccess)rc=sync;
    if(rc!=cudaSuccess || status) {
        err=std::string("protected KV write failed: ")+cudaGetErrorString(rc)+" cq="+std::to_string(status);
        return false;
    }
    return true;
}
bool v2_write_stage(const void* key,const QsaAttnPools& stage,int64_t first,int64_t count,
                    const KvDiskDev& disk,uint64_t file_off,void* stream,std::string& err) {
    GpuRing w{};
    if(!protected_writer(key,w,err))return false;
    if(count<=0 || count>disk.staging_blocks || first<0 || file_off>w.capacity ||
       uint64_t(count)*1024>w.capacity-file_off || disk.fmt!=kKvQ4 ||
       disk.half_scale_bytes!=64 || disk.half_code_bytes!=512) {
        err="protected stage size outside window";return false;
    }
    auto cs=static_cast<cudaStream_t>(stream);
    for(int64_t i=0;i<count;i+=w.payload_pages) {
        const int n=int(std::min<int64_t>(w.payload_pages,count-i));
        auto d=disk;
        d.stage_codes=w.data;
        d.stage_scales+=i*64;
        disk_pack_stage_kernel<<<std::min(n,96),128,0,cs>>>(stage,first+i,n,d,w.error);
        check("protected stage pack");
        kv_commit_wave<<<1,64,0,cs>>>(w,file_off+i*1024,n);
        check("protected stage commit");
    }
    return wait_commit(w,cs,err);
}
// Small decode tails originate in the host ring. Use the same bounded
// WRITE_FIXED queue. The sync here only replaces an existing blocking pwrite.
bool v2_write_tail(const void* key,const void* src,int64_t count,uint64_t off,std::string& err) {
    GpuRing w{};
    if(!protected_writer(key,w,err))return false;
    if(!src || count<=0 || count>w.payload_pages || off>w.capacity ||
       uint64_t(count)*1024>w.capacity-off){err="protected tail range";return false;}
    std::memcpy(reinterpret_cast<void*>(w.user_data_base),src,count*1024);
    kv_commit_wave<<<1,64>>>(w,off,int(count));
    return wait_commit(w,nullptr,err);
}
