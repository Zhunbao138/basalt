// In the full GPU path, a separate READ_FIXED-only ring owns the complete
// prefill window.  One CTA submits at most 512 x 128 KiB from the selected
// layer and waits for every CQE.  The CPU never generates its SQEs.
__global__ void kv_bulk_read_wave(GpuRing r,uint64_t offset,int pages) {
    __shared__ uint64_t off[512];
    __shared__ int pos[513];
    if(!r.bulk || pages<=0 || pages>int(r.payload_pages) || pages>65536 || r.op!=4){
        if(!threadIdx.x)atomicCAS(r.error,0,-EINVAL);
        return;
    }
    int count=(pages+127)/128;
    for(int j=threadIdx.x;j<count;j+=blockDim.x){
        off[j]=offset+uint64_t(j)*131072;
        pos[j]=j*128;
    }
    if(!threadIdx.x)pos[count]=pages;
    __syncthreads();
    if(!gpu_ring_issue(r,off,count,pos))gpu_ring_finish(r,pos);
}
__global__ void kv_bulk_restore(GpuRing r,QsaAttnPools stage,int first,int pages,
                                const uint16_t* k,const uint16_t* v){
    if(*r.error)return;
    for(int j=blockIdx.x;j<pages;j+=gridDim.x) {
        const uint8_t* src=r.data+uint64_t(j)*1024;
        fp4_join(stage,first+j,src,src+512,k+(first+j)*32,v+(first+j)*32,threadIdx.x,blockDim.x);
    }
}
void v2_bulk_read(GpuRing r,int layer,int off,int pages,cudaStream_t cs){
    if(layer<0 || layer>=10 || off<0 || pages<=0 || pages>65536 || uint64_t(off)+pages>r.capacity/10240)std::abort();
    kv_bulk_read_wave<<<1,256,0,cs>>>(r,uint64_t(layer*(r.capacity/10240)+off)*1024,pages);
    check("protected GPU bulk read");
}
void v2_bulk_unpack(GpuRing r,const QsaAttnPools& stage,int off,int pages,const uint16_t* k,
                    const uint16_t* v,cudaStream_t cs) {
    kv_bulk_restore<<<std::min(pages,192),128,0,cs>>>(r,stage,off,pages,k,v);
    check("protected GPU bulk unpack");
}
