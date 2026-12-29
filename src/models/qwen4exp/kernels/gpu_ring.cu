#include "basalt/platform/protected_window.hpp"
#include "gpu_ring.cuh"

#include <algorithm>
#include <atomic>
#include <thread>
#include <chrono>
#include <cstring>
#include <cstdio>
#include <cerrno>
#include <new>
#include <fcntl.h>
#include <linux/io_uring.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <unistd.h>

namespace {
static_assert(sizeof(io_uring_sqe)==64 && sizeof(io_uring_cqe)==16);
static_assert(offsetof(io_uring_sqe,off)==8 && offsetof(io_uring_sqe,addr)==16 &&
              offsetof(io_uring_sqe,len)==24 && offsetof(io_uring_sqe,user_data)==32 &&
              offsetof(io_uring_sqe,buf_index)==40 && offsetof(io_uring_cqe,res)==8);
static_assert(IORING_OP_READ_FIXED==4 && IORING_OP_WRITE_FIXED==5 && IOSQE_FIXED_FILE==1);

bool sysfail(std::string& e,const char* stage){
    const int n=errno;
    e=std::string(stage)+": "+strerror(n)+" ("+std::to_string(n)+")";
    return false;
}
bool cucheck(cudaError_t rc, std::string& e,const char *stage){
    if(rc==cudaSuccess) return true;
    e=std::string(stage)+": "+cudaGetErrorString(rc);
    (void)cudaGetLastError();
    return false;
}
struct Mapping {
    uint8_t* h=nullptr;
    uint8_t* d=nullptr;
    size_t len=0;
    bool pinned=false;
    bool map(size_t n,int fd,off_t offset,std::string& err){
        len=(n+4095)&~size_t(4095);
        void *p=mmap(nullptr,len,PROT_READ|PROT_WRITE,fd<0?(MAP_PRIVATE|MAP_ANONYMOUS|MAP_POPULATE):MAP_SHARED,fd,offset);
        if(p==MAP_FAILED)return sysfail(err,"mmap");
        h=static_cast<uint8_t*>(p);
        if(fd<0)memset(h,0,len);
        return true;
    }
    bool pin(std::string& err,const char* label){
        if(!cucheck(cudaHostRegister(h,len,cudaHostRegisterMapped),err,label)) return false;
        pinned=true;
        return cucheck(cudaHostGetDevicePointer(&d,h,0),err,"cudaHostGetDevicePointer");
    }
    void release(){
        if(pinned)cudaHostUnregister(h);
        if(h)munmap(h,len);
        *this={};
    }
};
struct Owner {
    int file=-1,ring=-1,dev=-1,lane=0,cpu=-1,qid=-1,anchor=-1;
    Mapping sqe,meta,payload;
    int *state=nullptr;
    std::atomic<bool> stopped{false};
    std::thread wake;
    std::atomic<uint64_t> wakeups{0};
    uint32_t *flags=nullptr,*head=nullptr,*tail=nullptr;
    void guard(){
        // The GPU submits each read itself. No host submission calls.
        // This thread handles a sleeping SQ poller after extended inactivity.
        while(!stopped.load(std::memory_order_relaxed)){
            if((__atomic_load_n(flags,__ATOMIC_ACQUIRE)&IORING_SQ_NEED_WAKEUP) &&
               __atomic_load_n(head,__ATOMIC_ACQUIRE)!=__atomic_load_n(tail,__ATOMIC_ACQUIRE)){
                long rc=syscall(SYS_io_uring_enter,ring,0u,0u,IORING_ENTER_SQ_WAKEUP,nullptr,0u);
                if(rc>=0)wakeups.fetch_add(1,std::memory_order_relaxed);
            }
            const bool asleep=__atomic_load_n(flags,__ATOMIC_ACQUIRE)&IORING_SQ_NEED_WAKEUP;
            std::this_thread::sleep_for(std::chrono::microseconds(asleep?150:1500));
        }
    }
    ~Owner(){
        stopped.store(true,std::memory_order_relaxed);
        if(wake.joinable())wake.join();
        if(ring>=0)close(ring);
        if(file>=0)close(file);
        if(state)cudaFree(state);
        sqe.release();meta.release();payload.release();
    }
};
bool setup(Owner& o,GpuRing& r,int fd,bool writing,unsigned bulk_pages,std::string& err){
    o.file=fcntl(fd,F_DUPFD_CLOEXEC,3);
    if(o.file<0) return sysfail(err,"dup file");
    constexpr unsigned depth=1024;
    io_uring_params p{};
    p.flags=IORING_SETUP_SQPOLL|IORING_SETUP_NO_SQARRAY|IORING_SETUP_SUBMIT_ALL;
    p.flags|=IORING_SETUP_R_DISABLED;
    p.sq_thread_idle=500;
    // This is a routing hint, not an exclusive claim to a hardware queue.
    if(o.anchor>=0){
        p.flags|=IORING_SETUP_ATTACH_WQ;
        p.wq_fd=unsigned(o.anchor);
    }
    {
        p.flags|=IORING_SETUP_NO_MMAP;
        if(!o.sqe.map(depth*64,-1,0,err) || !o.meta.map(65536,-1,0,err))return false;
        p.sq_off.user_addr=uintptr_t(o.sqe.h);
        p.cq_off.user_addr=uintptr_t(o.meta.h);
    }
    o.ring=int(syscall(SYS_io_uring_setup,depth,&p));
    if(o.ring<0)return sysfail(err,"io_uring_setup SQPOLL");
    if(p.sq_entries!=depth || p.cq_entries<depth ||
       (p.flags&IORING_SETUP_NO_SQARRAY)==0){err="unexpected io_uring capacity or flags";return false;}
    const size_t nmeta=p.cq_off.cqes+sizeof(io_uring_cqe)*p.cq_entries;
    if(o.meta.len<nmeta){err="io_uring metadata exceeds allocation";return false;}
    if(syscall(SYS_io_uring_register,o.ring,IORING_REGISTER_FILES,&o.file,1u)<0)
        return sysfail(err,"register fixed file");
    r.bulk=bulk_pages>0;
    r.payload_pages=r.bulk?bulk_pages:(writing?512u:depth);
    if(!o.payload.map(r.payload_pages*1024,-1,0,err))return false;
    iovec v{o.payload.h,o.payload.len};
    if(syscall(SYS_io_uring_register,o.ring,IORING_REGISTER_BUFFERS,&v,1u)<0)
        return sysfail(err,"register fixed buffer");
    // All file and buffer registration finishes before the disabled ring
    // can run. Allow exactly one fixed operation per ring. In particular
    // prohibit URING_CMD, FILES_UPDATE, IOSQE_IO_LINK and CQE_SKIP_SUCCESS.
    io_uring_restriction rules[4]{};
    rules[0].opcode=IORING_RESTRICTION_REGISTER_OP;
    rules[0].register_op=IORING_REGISTER_PROBE;
    rules[1].opcode=IORING_RESTRICTION_SQE_OP;
    rules[1].sqe_op=writing?IORING_OP_WRITE_FIXED:IORING_OP_READ_FIXED;
    rules[2].opcode=IORING_RESTRICTION_SQE_FLAGS_ALLOWED;
    rules[2].sqe_flags=IOSQE_FIXED_FILE;
    rules[3].opcode=IORING_RESTRICTION_SQE_FLAGS_REQUIRED;
    rules[3].sqe_flags=IOSQE_FIXED_FILE;
    auto reg=[&](unsigned op,void* data,unsigned n){
        return syscall(SYS_io_uring_register,o.ring,op,data,n);
    };
    if(reg(IORING_REGISTER_RESTRICTIONS,rules,4)<0) return sysfail(err,"restrict ring");
    if(reg(IORING_REGISTER_ENABLE_RINGS,nullptr,0)<0) return sysfail(err,"enable restricted ring");
    for(unsigned op:{IORING_UNREGISTER_FILES,IORING_UNREGISTER_BUFFERS}){
        if(reg(op,nullptr,0)!=-1 || errno!=EACCES){
            err="fixed registrations are not sealed";return false;
        }
    }
    if(!o.sqe.pin(err,"register SQEs") || !o.meta.pin(err,"register CQ and head/tail") ||
       !o.payload.pin(err,"register read payload"))return false;
    if(!cucheck(cudaMalloc(&o.state,3*sizeof(int)),err,"allocate state") ||
       !cucheck(cudaMemset(o.state,0,3*sizeof(int)),err,"zero state") ||
       !cucheck(cudaStreamSynchronize(nullptr),err,"init state sync"))return false;
    o.flags=reinterpret_cast<uint32_t*>(o.meta.h+p.sq_off.flags);
    o.head=reinterpret_cast<uint32_t*>(o.meta.h+p.sq_off.head);
    o.tail=reinterpret_cast<uint32_t*>(o.meta.h+p.sq_off.tail);
    try { o.wake=std::thread([&o]{o.guard();}); }
    catch(...){err="SQPOLL wake guard startup failed";return false;}
    r.data=o.payload.d;
    r.error=o.state;
    r.cursor=reinterpret_cast<uint32_t*>(o.state+1);
    r.count=r.cursor+1;
    r.sq_head=reinterpret_cast<uint32_t*>(o.meta.d+p.sq_off.head);
    r.dropped=reinterpret_cast<uint32_t*>(o.meta.d+p.sq_off.dropped);
    r.overflow=reinterpret_cast<uint32_t*>(o.meta.d+p.cq_off.overflow);
    r.capacity=kvwin::capacity();
    r.op=rules[1].sqe_op;
    static std::atomic<unsigned> generation{0x51500001};
    r.cookie=generation.fetch_add(1);
    r.sq_tail=reinterpret_cast<uint32_t*>(o.meta.d+p.sq_off.tail);
    r.cq_head=reinterpret_cast<uint32_t*>(o.meta.d+p.cq_off.head);
    r.cq_tail=reinterpret_cast<uint32_t*>(o.meta.d+p.cq_off.tail);
    r.sqes=reinterpret_cast<uint4*>(o.sqe.d);
    r.cqes=reinterpret_cast<const uint4*>(o.meta.d+p.cq_off.cqes);
    r.user_data_base=uintptr_t(o.payload.h);
    r.sq_mask=p.sq_entries-1;r.cq_mask=p.cq_entries-1;
    r.owner=&o;
    std::fprintf(stderr,"GPU_RING device=%d SQPOLL NO_MMAP=1 protected=1 op=%u NO_SQARRAY=1 fixed_file=1 fixed_buffer=1 sq=%u cq=%u page_bytes=1024 bulk=%u payload_pages=%u\n",o.dev,r.op,p.sq_entries,p.cq_entries,r.bulk,r.payload_pages);
    return true;
}
}
bool gpu_ring_create(GpuRing& r,int fd,int dev,std::string& err,bool writing,unsigned bulk_pages,int lane,const GpuRing* share){
    err.clear();
    if(r.owner){err="ring already open";return false;}
    r={};
    if(bulk_pages && (writing || bulk_pages<1024 || bulk_pages>65536 || bulk_pages%1024)){
        err="invalid GPU bulk capacity";return false;
    }
    if(!kvwin::validate(fd,dev,err)) return false;
    int old=0;
    if(!cucheck(cudaGetDevice(&old),err,"current device") ||
       !cucheck(cudaSetDevice(dev),err,"set device"))return false;
    bool ok=false;
    Owner* o=new(std::nothrow) Owner;
    if(!o) err="allocate ring owner";
    else {
        o->dev=dev;o->lane=lane;
        auto* shared=share?static_cast<Owner*>(share->owner):nullptr;
        const bool join=share && getenv("KV_SHARE_POLL") && *getenv("KV_SHARE_POLL")=='1';
        if(join && (!shared || shared->dev!=dev || shared->ring<0 || shared->anchor>=0 ||
                  !kvwin::validate(shared->file,dev,err))){
            err="invalid anchor for poller";ok=false;
        }else{
            // The anchor stays alive throughout setup. Only SQPOLL and
            // worker resources are shared. Fixed files, fixed buffers,
            // opcodes, SQEs and completion state remain separate.
            if(join){
                o->anchor=shared->ring;
                o->qid=shared->qid;
                o->cpu=shared->cpu;
            }
            ok=setup(*o,r,fd,writing,bulk_pages,err);
        }
        if(!ok) { delete o; r={}; }
    }
    if(old!=dev)cudaSetDevice(old);
    return ok;
}
void gpu_ring_destroy(GpuRing& r){
    Owner* o=static_cast<Owner*>(r.owner);
    if(!o)return;
    int old=-1;
    cudaGetDevice(&old);
    if(old!=o->dev)cudaSetDevice(o->dev);
    int s[3]{};
    if(cudaMemcpy(s,o->state,sizeof(s),cudaMemcpyDeviceToHost)==cudaSuccess)
        std::fprintf(stderr,"GPU_RING device=%d completed=%u in_flight=%u error=%d host_wakeups=%llu op=%u bulk=%u lane=%d cpu=%d qtarget=%d shared_poll=%d\n",o->dev,unsigned(s[1]),unsigned(s[2]),s[0],(unsigned long long)o->wakeups.load(),r.op,r.bulk,o->lane,o->cpu,o->qid,int(o->anchor>=0));
    const int used=o->dev;
    delete o;r={};
    if(old>=0 && old!=used)cudaSetDevice(old);
}
