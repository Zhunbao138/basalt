#pragma once
#include <cuda_runtime.h>
#include <cstdint>
#include <string>
#include <cerrno>

// One owner per ring. The device only receives a borrowed POD by value.
// Launch one CTA for each operation, with a single in-flight batch.
// All threads in that CTA must call both operations with the same arguments,
// either in one kernel or two kernels in the same stream. Do not release until
// all operations (including graphs) have quiesced. Lengths are expressed in units of 1024 B.
struct GpuRing {
    uint8_t* data;
    int* error;
    uint32_t* cursor;
    uint32_t* count;
    uint32_t* sq_tail;
    uint32_t* cq_head;
    uint32_t* cq_tail;
    uint4* sqes;
    const uint4* cqes;
    uint64_t user_data_base;
    uint32_t sq_mask, cq_mask;
    uint32_t* sq_head;
    const uint32_t *dropped,*overflow;
    uint64_t capacity;
    uint32_t cookie, op, payload_pages, bulk;
    void* owner;
};
bool gpu_ring_create(GpuRing& r,int fd,int dev,std::string& err,bool write=false,unsigned bulk_pages=0,int lane=0,const GpuRing* share=nullptr);
void gpu_ring_destroy(GpuRing& r);

#if defined(__CUDACC__)
namespace gpu_ring_detail {
__device__ __forceinline__ uint32_t acquire32(const uint32_t* p){
    uint32_t x;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(x) : "l"(p) : "memory"); return x;
}
__device__ __forceinline__ void publish32(uint32_t* p,uint32_t v){
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(p),"r"(v) : "memory");
}
__device__ __forceinline__ unsigned long long now(){
    unsigned long long v;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(v)); return v;
}
} // namespace gpu_ring_detail
__device__ __forceinline__ int gpu_ring_issue(GpuRing r,const uint64_t* offsets,int count,const int* pos=nullptr){
    if(!r.data) return -ENODEV;
    const int t=threadIdx.x;
    if(!t && !*r.error){
        if(count<0 || count>1024 || (count && !offsets)) *r.error=-EINVAL;
        else if(*r.count) *r.error=-EBUSY;
        else if(count && (gpu_ring_detail::acquire32(r.sq_head)!=*r.cursor ||
                  gpu_ring_detail::acquire32(r.cq_tail)!=*r.cursor ||
                  gpu_ring_detail::acquire32(r.dropped) || gpu_ring_detail::acquire32(r.overflow)))
            *r.error=-EPROTO;
    }
    __syncthreads();
    if(__syncthreads_or(*r.error!=0)) return *r.error;
    if(!count) return 0;
    const uint32_t base=*r.cursor;
    for(int i=t;i<count;i+=blockDim.x){
        const uint64_t off=offsets[i];
        if((off & 1023u) || (off>>63)) {atomicCAS(r.error,0,-EINVAL); continue;}
        const int begin=pos?pos[i]:i, end=pos?pos[i+1]:i+1;
        if(begin<0 || end<=begin || end>int(r.payload_pages) || end-begin>((r.op==5 || r.bulk)?128:32) || (i==0 && begin)){atomicCAS(r.error,0,-EINVAL);continue;}
        const uint64_t len=uint64_t(end-begin)*1024u;
        if(len>r.capacity || off>r.capacity-len){atomicCAS(r.error,0,-ERANGE);continue;}
        const uint64_t addr=r.user_data_base+uint64_t(begin)*1024;
        uint4* q=r.sqes+4*((base+i)&r.sq_mask);
        // READ_FIXED = 4, WRITE_FIXED = 5, IOSQE_FIXED_FILE = 1. File slot and
        // fixed buffer slot zero are registered on the host at create time.
        q[0]=make_uint4((0x100u|r.op),0u,uint32_t(off),uint32_t(off>>32));
        q[1]=make_uint4(uint32_t(addr),uint32_t(addr>>32),1024u*uint32_t(end-begin),0u);
        q[2]=make_uint4(base+i,r.cookie ^ base,0u,0u);
        q[3]=make_uint4(0u,0u,0u,0u);
    }
    // Every SQE writer completes its system writes before publishing the tail.
    __threadfence_system();
    __syncthreads();
    if(!t && !*r.error){
        *r.count=count;
        gpu_ring_detail::publish32(r.sq_tail,base+count);
    }
    __syncthreads();
    return *r.error;
}
__device__ __forceinline__ int gpu_ring_finish(GpuRing r,const int* pos=nullptr){
    if(!r.data) return -ENODEV;
    const int t=threadIdx.x;
    const uint32_t n=*r.count, base=*r.cursor;
    if(__syncthreads_or(!n || *r.error)) return *r.error;
    __shared__ uint32_t seen[32];
    for(int i=t;i<32;i+=blockDim.x) seen[i]=0;
    if(!t){
        const unsigned long long start=gpu_ring_detail::now();
        for(;;){
            const uint32_t completed=gpu_ring_detail::acquire32(r.cq_tail)-base;
            if(completed==n && gpu_ring_detail::acquire32(r.sq_head)==base+n) break;
            if(completed>n) {*r.error=-EPROTO; break;}
            if(gpu_ring_detail::now()-start>2000000000ULL){*r.error=-ETIMEDOUT;break;}
            __nanosleep(64);
        }
    }
    __syncthreads();
    if(__syncthreads_or(*r.error!=0)) return *r.error;
    // The barrier after the system-scope acquire makes the CQEs and
    // DMA buffer observable to all consumers in this CTA.
    for(uint32_t i=t;i<n;i+=blockDim.x){
        const uint4 c=r.cqes[(base+i)&r.cq_mask];
        const uint32_t j=c.x-base;
        if(c.y!=(r.cookie ^ base) || c.w || j>=n || (atomicOr(seen+(j>>5),1u<<(j&31)) & (1u<<(j&31))))
            atomicCAS(r.error,0,-EPROTO);
        else if(c.z!=1024u*(pos?uint32_t(pos[j+1]-pos[j]):1u))
            atomicCAS(r.error,0,int(c.z)<0 ? int(c.z) : -EIO);
    }
    __syncthreads();
    if(!t){
        if(!*r.error && (gpu_ring_detail::acquire32(r.dropped) ||
             gpu_ring_detail::acquire32(r.overflow))) *r.error=-EOVERFLOW;
        gpu_ring_detail::publish32(r.cq_head,base+n);
        *r.count=0; *r.cursor=base+n;
    }
    __syncthreads();
    return *r.error;
}
#endif
