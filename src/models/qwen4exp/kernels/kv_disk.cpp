#include "prompt_lease.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/core/elastic_array.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/platform/protected_window.hpp"
extern thread_local int kv_cap_rank;
#include <cstdint>
extern thread_local int v2_scratch_fd;
// src/models/qwen4exp/kernels/kv_disk.cpp - host lifecycle and DirectFile I/O worker for disk-backed KV (INT8 or FP16).
#include "basalt/models/qwen4exp/kernels/kv_disk.hpp"

#include <cuda_runtime.h>
#include "gpu_ring.cuh"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <type_traits>

#include "basalt/kernels/wait_abort.hpp"
#include "basalt/log.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q8.hpp"
#include "basalt/platform/clock.hpp"
#include "basalt/platform/compiler.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/system.hpp"
// Linux O_DIRECT prefill pipeline, one instance per rank. Parallel read-ahead
// into a 72 MiB pinned window. Before reusing a window, drain all CPU readers
// and the CUDA stream that consumes it. No speculative KV is ever appended.
#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <map>
#include <thread>
#include <unistd.h>
#include <cerrno>
namespace basalt::kernels {
bool v2_start_bulk(GpuRing&,int,int,int,std::string&,const void*);
void v2_bulk_read(GpuRing,int,int,int,cudaStream_t);
void v2_bulk_unpack(GpuRing,const QsaAttnPools&,int,int,const uint16_t*,const uint16_t*,cudaStream_t);
namespace {
#include "prompt_tier.inc"
struct Ahead {
    PromptTier prompt;
    static constexpr int Chunk=2048, Width=32, W=3, Window=Chunk*Width;
    int fd=-1, layer=-1, first=0, count=0, jobs=0, assigned=0, done=0;
    bool quit=false;
    uint8_t* data=nullptr;
    uint8_t* gpu=nullptr;
    const uint16_t *ks=nullptr,*vs=nullptr;
    std::mutex mu, lease;
    std::condition_variable queued,finished;
    int ready[Width]{};
    std::array<std::thread,W> workers;
    long long pref=0,consumed=0,read=0,late=0;
#include "bulk_ahead.inc"
    const void* key;
    int page_base, layer_pages;
    Ahead(int f, const void* owner, int base, int blocks) : fd(f), key(owner), page_base(base), layer_pages(blocks) {}
    void init(){
        if(auto* size=std::getenv("KV_BULK_MIB");size && std::atoi(size)){
            init_bulk(std::atoi(size));return;
        }
        if(cudaHostAlloc(&data,size_t(Window)*1152,cudaHostAllocMapped)!=cudaSuccess ||
           cudaHostGetDevicePointer(&gpu,data,0)!=cudaSuccess){
            std::fprintf(stderr,"Cannot map prefill staging\n");std::abort();
        }
        for(auto& w:workers)w=std::thread([this]{run();});
    }
    void run(){
        std::unique_lock<std::mutex> lk(mu);
        while(true){
            queued.wait(lk,[&]{return quit||assigned<jobs;});
            if(quit)return;
            int j=assigned++;
            int local=j*Chunk, b=first+local, num=std::min(Chunk,count-local);
            uint64_t off=uint64_t(layer*(kvwin::capacity()/10240)+page_base+b)*1024;
            uint8_t* buf=data+local*1024;
            auto* scales=data+Window*1024+local*128;
            lk.unlock();
            ssize_t n;
            do {n=::pread(fd,buf,num*1024,off);}while(n<0&&errno==EINTR);
            bool ok=n==num*1024;
            if(ok && ks && vs) for(int i=0;i<num;++i) {
                std::memcpy(scales+i*128,ks+(b+i)*32,64);
                std::memcpy(scales+i*128+64,vs+(b+i)*32,64);
            }
            lk.lock();
            ready[j]=ok?1:-1; ++done;
            finished.notify_one();
        }
    }
    void discard(){
        if(bulk.owner){
            if(layer>=0 && !status(io_stream))std::exit(2);
            layer=-1;return;
        }
        std::unique_lock<std::mutex> lk(mu);
        finished.wait(lk,[&]{return jobs==done;});
        layer=-1;
    }
    void start(int l,int off,int n,const uint16_t* k,const uint16_t* v){
        if(bulk.owner) {
            if(layer>=0)discard();
            layer=l;first=off;count=n;ks=k;vs=v;
            fetch(l,off,n,io_stream);
            cu(cudaEventRecord(event,io_stream),"signal read completion");
            return;
        }
        std::lock_guard<std::mutex> lk(mu);
        if(done!=jobs||n>Window||n<=0||l<0||l>=10||off<0||off>layer_pages-n)std::abort();
        layer=l; first=off; count=n;ks=k;vs=v;
        std::fill_n(ready,Width,0);
        assigned=done=0;
        read+=n;
        jobs=(n+Chunk-1)/Chunk;
        queued.notify_all();
    }
    bool get(int l,int blocks,const uint16_t* k,const uint16_t* v,
             const QsaAttnPools& stage,KvDiskDev dev,void* stream,std::string& err){
        if(bulk.owner)return restore(l,blocks,k,v,stage,static_cast<cudaStream_t>(stream),err);
        int off=0;
        while(off<blocks) {
            int n=std::min(blocks-off,Window);
            if(layer!=l||first!=off||count!=n||ks!=k||vs!=v) {
                discard(); start(l,off,n,k,v);
            } else {
                consumed+=n;
                std::lock_guard<std::mutex> lk(mu);
                late+=jobs-done;
            }
            bool ok=true;
            for(int j=0;j<jobs;++j) {
                std::unique_lock<std::mutex> lk(mu);
                finished.wait(lk,[&]{return ready[j]!=0;});
                if(ready[j]!=1){ok=false;break;}
                lk.unlock();
                int i=j*Chunk;
                dev.stage_codes=gpu+i*1024;
                dev.stage_scales=reinterpret_cast<uint16_t*>(gpu+Window*1024+i*128);
                kv_disk_unpack_to_stage(stage,off+i,std::min(Chunk,n-i),dev,stream);
            }
            discard();
            auto rc=cudaStreamSynchronize(static_cast<cudaStream_t>(stream));
            if(!ok || rc!=cudaSuccess){
                err=ok?cudaGetErrorString(rc):"prefill direct read failed or incomplete";return false;
            }
            off+=n;
        }
        return true;
    }
    ~Ahead(){
        if(bulk.owner){
            discard();
            close_slices();
            cu(cudaEventDestroy(event),"release event");
            cu(cudaStreamDestroy(io_stream),"release stream");
            std::fprintf(stderr,"GPU_BULK rank=%d pages=%lld ops=%lld next=%lld reused=%lld late=%lld window=%d\n",rank,read,bulk_ops,pref,consumed,late,window);
            gpu_ring_destroy(bulk);return;
        }
        {std::lock_guard<std::mutex> lk(mu);quit=true;queued.notify_all();}
        for(auto& w:workers)if(w.joinable())w.join();
        if(data) cudaFreeHost(data);
        std::fprintf(stderr,"AHEAD issued=%lld next=%lld reused=%lld late_chunks=%lld\n",read,pref,consumed,late);
    }
};
std::mutex ahead_mu;
// Prompt history is staged one layer at a time. Keep one 72 MiB staging
// window and three readers per rank, rather than per concurrent conversation.
// The lease covers calls into get/start. A different slot drains in-flight
// reads before replacing the descriptor, scales or page base.
struct Binding {
    std::shared_ptr<Ahead> pipe;
    int fd, base, pages, rank;
    bool share;
};
std::map<const void*,Binding> pipelines;
struct Lease {
    std::shared_ptr<Ahead> pipe;
    std::unique_lock<std::mutex> guard;
    explicit operator bool() const {return bool(pipe);}
    Ahead* operator->() const {return pipe.get();}
};
Lease find_ahead(const void* k){
    std::unique_lock<std::mutex> lk(ahead_mu);
    const auto it=pipelines.find(k);
    if(it==pipelines.end()) return {};
    const Binding b=it->second;
    lk.unlock();
    Lease use{b.pipe, std::unique_lock<std::mutex>(b.pipe->lease)};
    if (use->key!=k) {
        use->discard();
        use->key=k;
        use->fd=b.fd;
        use->page_base=b.base;
        use->layer_pages=b.pages;
    }
    return use;
}
void add_ahead(const void* key,int fd,int base,int pages){
    auto enabled=[](const char* k){auto v=std::getenv(k); return v && atoi(v)!=0;};
    if(!enabled("V2_PIPELINE"))return;
    int rank=-1;
    if(cudaGetDevice(&rank)!=cudaSuccess)std::abort();
    const bool share=enabled("BKV_STAGING") && !enabled("KV_BULK_MIB") && !enabled("MISS_WORKSPACE");
    std::lock_guard<std::mutex> lk(ahead_mu);
    std::shared_ptr<Ahead> a;
    if (share) for(const auto& entry:pipelines) {
        auto& b=entry.second;
        if (b.share && rank==b.rank) {a=b.pipe; break;}
    }
    if (!a) {
        a=std::make_shared<Ahead>(fd,key,base,pages);a->init();
        if(share)a->prompt.open(rank,pages);
        std::fprintf(stderr,"PREFILL_PIPE rank=%d shared=%d pages=%d\n",rank,int(share),a->window);
    }
    pipelines.emplace(key,Binding{std::move(a),fd,base,pages,rank,share});
}
}
// The owner drains the prefill stream before this export and retires the
// decode binding before any subsequent prompt can reclaim it.
bool prompt_view(const void* key,const uint8_t*& host,PromptPages& layout) {
    auto lease=find_ahead(key);
    if(!lease || lease->prompt.history.find(key)<0 || !lease->prompt.mapped)return false;
    const auto& p=lease->prompt;
    host=p.buf; layout.mapped=p.mapped;
    layout.planes=p.planes;layout.pages=p.pages;layout.chunks=p.pages/PromptPages::group;
    p.history.export_ranges(layout,p.bands);
    return true;
}
// Reuse the 72 MiB prefill staging buffer. No additional pinned mirror.
int miss_window(const void* key){
    auto p=find_ahead(key);
    return p?p->window:65536;
}
bool miss_next(const void* key,int layer,int off,int n,const uint8_t*& data){
    auto p=find_ahead(key);
    if(!p || n>p->window)return false;
    p->discard();
    p->start(layer,off,n,nullptr,nullptr);
    p->discard();
    for(int i=0;i<p->jobs;++i)if(p->ready[i]!=1)return false;
    data=p->gpu;
    return true;
}
void miss_drop(const void*,const void*);
void pp_release(const void* key){
    std::unique_lock<std::mutex> lk(ahead_mu);
    const auto it=pipelines.find(key);
    if (it==pipelines.end()) return;
    auto a=it->second.pipe;
    pipelines.erase(it);
    lk.unlock();
    std::lock_guard<std::mutex> guard(a->lease);
    if (a->key==key) { a->discard(); a->key=nullptr; }
    a->prompt.history.release(key);
}
}


namespace basalt::kernels {
void v2_begin(const void*,int,int,int64_t,int64_t,int,int,uint8_t*,int,KvDiskBacking*);
void v2_scales(const void*,int,uint16_t*,uint16_t*,size_t);
void v2_end(const void*);
bool v2_write_stage(const void*,const QsaAttnPools&,int64_t,int64_t,const KvDiskDev&,uint64_t,void*,std::string&);
bool v2_write_tail(const void*,const void*,int64_t,uint64_t,std::string&);
uint8_t* nn_host(const void*,int);
void nn_stage(const void*,int,const QsaAttnPools&,int,void*);
namespace {

constexpr int64_t kFlushBatchBlocks = kKvDiskFlushBatchBlocks;   // 1 MiB contiguous aligned DirectFile writes
constexpr uint32_t kMaxReadInFlight = kKvDiskMaxReadInFlight;    // bounded async DirectFile read queue depth
constexpr uint32_t kMaxCoalesceBlocks = 64;                      // 256 KiB cap per contiguous DirectFile read
constexpr int kDirectWorkers = 4;

template <typename T>
bool alloc_mapped(size_t count, T** out_h, T** out_d, std::string& err, const char* label) {
    void* h = nullptr;
    void* d = nullptr;
    const size_t bytes = count * sizeof(T);
    const cudaError_t e1 = cudaHostAlloc(&h, bytes, cudaHostAllocMapped | cudaHostAllocPortable);
    if (e1 != cudaSuccess) {
        err = std::string(label) + ": cudaHostAlloc: " + cudaGetErrorString(e1);
        return false;
    }
    std::memset(h, 0, bytes);
    const cudaError_t e2 = cudaHostGetDevicePointer(&d, h, 0);
    if (e2 != cudaSuccess) {
        cudaFreeHost(h);
        err = std::string(label) + ": cudaHostGetDevicePointer: " + cudaGetErrorString(e2);
        return false;
    }
    *out_h = static_cast<T*>(h);
    *out_d = static_cast<T*>(d);
    return true;
}

template <typename T>
void free_mapped(T*& h, T*& d) {
    if (h != nullptr) {
        cudaFreeHost(h);
        h = nullptr;
    }
    d = nullptr;
}

bool alloc_direct_mapped(size_t bytes, uint8_t** out_h, uint8_t** out_d, std::string& err, const char* label) {
    void* h = platform::DirectFile::alloc_aligned(bytes);
    if (h == nullptr) {
        err = std::string(label) + ": aligned allocation failed";
        return false;
    }
    std::memset(h, 0, bytes);
    const cudaError_t e1 = cudaHostRegister(h, bytes, cudaHostRegisterMapped | cudaHostRegisterPortable);
    if (e1 != cudaSuccess) {
        (void) cudaGetLastError();
        platform::DirectFile::free_aligned(h);
        err = std::string(label) + ": cudaHostRegister: " + cudaGetErrorString(e1);
        return false;
    }
    void* d = nullptr;
    const cudaError_t e2 = cudaHostGetDevicePointer(&d, h, 0);
    if (e2 != cudaSuccess) {
        if (cudaHostUnregister(h) != cudaSuccess) (void) cudaGetLastError();
        platform::DirectFile::free_aligned(h);
        err = std::string(label) + ": cudaHostGetDevicePointer: " + cudaGetErrorString(e2);
        return false;
    }
    *out_h = static_cast<uint8_t*>(h);
    *out_d = static_cast<uint8_t*>(d);
    return true;
}

void free_direct_mapped(uint8_t*& h, uint8_t*& d) {
    if (h != nullptr) {
        if (cudaHostUnregister(h) != cudaSuccess) (void) cudaGetLastError();
        platform::DirectFile::free_aligned(h);
        h = nullptr;
    }
    d = nullptr;
}

}  // namespace

// Ten disjoint layer prefixes within one graph-stable host range per rank.
// A layer owns only the committed part of its plane. The file layout, prefix
// boundary and addresses seen by the GPU never depend on the mapped length.
struct KvDiskBacking::PrefixPlanes {
    core::ElasticArray layer[10];
};

KvDiskBacking::KvDiskBacking() = default;

bool KvDiskBacking::resize_prefix_pair(KvDiskBacking* a, KvDiskBacking* b,
                                       int64_t end, bool retire, std::string& err) {
    if ((!a || !a->prefix_planes_) && (!b || !b->prefix_planes_)) return true;
    if (!a || !b || !a->prefix_planes_ || !b->prefix_planes_ ||
        a->hot_pages_ != b->hot_pages_ || a->mapped_bytes_ != b->mapped_bytes_ ||
        a->disk_slot_ != b->disk_slot_) {
        err = "inconsistent TP2 host prefixes";
        return false;
    }
    // Retire only after the slot's readers and asynchronous I/O have drained.
    // During a rewind the live prefix and its speculative tail remain mapped.
    if (retire && end > 0) return true;
    const uint64_t was = a->mapped_bytes_ / 10;
    const uint64_t cells = uint64_t(std::clamp<int64_t>(end, 0, 262144));
    const uint64_t want = retire ? 0 : std::min<uint64_t>(a->hot_pages_, (cells + 259) / 4) * 1024;
    if (!retire && want <= was) return true;
    if (retire && !was) return true;
    if (!retire) {
        const auto grain = core::vmm::host_granularity();
        if (!grain || platform::available_memory() <
                20 * (((want + grain - 1) / grain) * grain - was) + (4096ull << 20)) {
            err = "insufficient RAM for both TP2 host prefixes";
            return false;
        }
    } else {
        for (auto* p : {a, b}) if (auto io = find_ahead(p->d_doorbell_)) io->discard();
    }
    for (auto* p : {a, b}) {
        for (auto& plane : p->prefix_planes_->layer) {
            if (retire) {
                plane.trim(0);
                if (!plane.usable() || plane.backed()) {
                    err = "could not release TP2 host prefix";
                    p->latch_error(err);
                    return false;
                }
            } else if (!plane.ensure(want, 0, err)) {
                for (auto* old : {a, b}) {
                    for (auto& part : old->prefix_planes_->layer) {
                        part.trim(was);
                        if (!part.usable() || part.backed() != was) {
                            err = "could not roll back TP2 host prefix";
                            old->latch_error(err);
                        }
                    }
                }
                return false;
            }
        }
    }
    for (auto* p : {a, b}) {
        p->actual_bytes_.pinned -= p->mapped_bytes_;
        p->mapped_bytes_ = 10 * p->prefix_planes_->layer[0].backed();
        p->actual_bytes_.pinned += p->mapped_bytes_;
    }
    basalt::log::info("basalt", "TP_HOST_VMM slot=%d end=%lld retire=%d before=%llu after=%llu",
                      a->disk_slot_, (long long) end, int(retire),
                      (unsigned long long) (was * 20), (unsigned long long) (2 * a->mapped_bytes_));
    return true;
}

KvDiskBacking::~KvDiskBacking() { release(); }

bool KvDiskBacking::init(const std::string& dir, int n_layers, int64_t max_blocks, const QsaShapes& s, std::string& err,
                         int64_t ring_blocks, int64_t staging_blocks, int fmt, int disk_slot, int resident_blocks) {
    release();

    if (dir.empty()) {
        err = "kv_disk: --kv-disk directory is empty";
        return false;
    }
    if (n_layers <= 0 || max_blocks <= 0 || ring_blocks <= 0 || staging_blocks <= 0) {
        err = "kv_disk: invalid dimensions for backing store";
        return false;
    }
    if (fmt != kKvInt8 && fmt != kKvF16 &&
        !(fmt == kKvQ4 && s.head_dim == 256 && s.n_head_kv == 1 && s.page_size == 4)) {
        err = "kv_disk: unsupported format or TP2 NVFP4 shape";
        return false;
    }

    const int64_t rows = (int64_t) s.n_head_kv * (int64_t) s.page_size;
    const int elem_bytes = fmt == kKvF16 ? 2 : 1;
    const int half_codes = fmt == kKvQ4 ? int(rows * s.head_dim / 2) : int(rows * s.head_dim * elem_bytes);
    const int scale_elems = fmt == kKvQ4 ? int(rows * s.head_dim / 32)
                          : fmt == kKvInt8 ? int(rows * (s.head_dim / KV_Q8_GROUP)) : 0;
    const int half_scales = scale_elems * (int) sizeof(uint16_t);
    const int64_t page_bytes = (int64_t) half_codes * 2;   // one block: K + V (INT8 4096 B, FP16 8192 B)
    if (half_codes % 16 != 0 || half_scales % 16 != 0) {
        err = "kv_disk: block byte runs must be 16-byte aligned";
        return false;
    }

    if (!platform::make_dirs(dir)) {
        err = "kv_disk: failed to create directory '" + dir + "'";
        return false;
    }

    char name_buf[128];
    std::snprintf(name_buf, sizeof(name_buf), "kv_disk_%lld_%llx.bin", (long long) platform::process_id(),
                  (unsigned long long) reinterpret_cast<uintptr_t>(this));
    const char sep = (dir.back() == '/' || dir.back() == '\\') ? '\0' : '/';
    file_path_ = sep ? (dir + sep + name_buf) : (dir + name_buf);

    if (fmt == kKvQ4) {
        if(n_layers!=10 || (max_blocks!=262144 && max_blocks!=131072 && max_blocks!=65536) || page_bytes!=1024 ||
           resident_blocks<1 || disk_slot<0 || disk_slot>=16 ||
           uint64_t(disk_slot+1)*max_blocks>kvwin::capacity()/10240 ||
           (std::getenv("NN_HOT") && std::atoi(std::getenv("NN_HOT"))) ||
           cudaGetDevice(&kv_cap_rank)!=cudaSuccess || (kv_cap_rank!=0 && kv_cap_rank!=1)) {
            kv_cap_rank=-1;
            err="bounded KV: require TP2 Qwen4 256K/512K/1M NVFP4 and no host mirror";return false;
        }
    }
    if (!file_.create_rw_exclusive(file_path_, err, kDirectWorkers)) {
        // exclusive create: a false here means we did not create the file (it already existed, or the create
        // failed), so there is nothing of ours to remove.
        file_path_.clear();
        return false;
    }

    n_layers_ = n_layers;
    max_blocks_ = max_blocks;
    disk_slot_ = disk_slot;
    ring_blocks_ = ring_blocks;
    staging_blocks_ = staging_blocks;
    shapes_ = s;
    half_code_bytes_ = half_codes;
    half_scale_bytes_ = half_scales;
    half_scale_elems_ = scale_elems;
    page_bytes_ = page_bytes;
    fmt_ = fmt;

    auto cleanup_on_fail = [&]() { release(); };

    auto alloc_pin = [&](auto count, auto** out_h, auto** out_d, const char* label) -> bool {
        if (count == 0) return true;   // FP16: no scale buffers
        using Elem = std::remove_pointer_t<std::remove_reference_t<decltype(*out_h)>>;
        if (!alloc_mapped<Elem>((size_t) count, out_h, out_d, err, label)) return false;
        actual_bytes_.pinned += (uint64_t) count * sizeof(Elem);
        return true;
    };

    const size_t stage_code_bytes = (size_t) staging_blocks_ * (size_t) page_bytes_;
    if (!alloc_pin(1, &h_doorbell_, &d_doorbell_, "kv_disk doorbell") ||
        !alloc_pin(staging_blocks_, &h_miss_blocks_, &d_miss_blocks_, "kv_disk miss_blocks") ||
        !alloc_pin(staging_blocks_, &h_miss_slots_, &d_miss_slots_, "kv_disk miss_slots") ||
        !alloc_pin((size_t) staging_blocks_ * 2 * (size_t) half_scale_elems_, &h_stage_scales_, &d_stage_scales_,
                   "kv_disk stage_scales") ||
        !alloc_pin(n_layers_, &h_flushed_blocks_, &d_flushed_blocks_, "kv_disk flushed_blocks")) {
        cleanup_on_fail();
        return false;
    }
    if (!alloc_direct_mapped(stage_code_bytes, &h_stage_codes_, &d_stage_codes_, err, "kv_disk stage_codes")) {
        cleanup_on_fail();
        return false;
    }
    actual_bytes_.pinned += stage_code_bytes;
    wait_abort_init();

    const size_t ring_idx_bytes = (size_t) staging_blocks_ * sizeof(int32_t);
    if (cudaMalloc(&d_ring_blocks_, ring_idx_bytes) != cudaSuccess) {
        err = "kv_disk: cudaMalloc ring index buffers failed";
        cleanup_on_fail();
        return false;
    }
    actual_bytes_.vram += ring_idx_bytes;
    if (cudaMalloc(&d_ring_slots_, ring_idx_bytes) != cudaSuccess) {
        err = "kv_disk: cudaMalloc ring index buffers failed";
        cleanup_on_fail();
        return false;
    }
    actual_bytes_.vram += ring_idx_bytes;
    if (cudaMalloc(&d_dev_ctl_, sizeof(KvDiskDevCtl)) != cudaSuccess ||
        cudaMemset(d_dev_ctl_, 0, sizeof(KvDiskDevCtl)) != cudaSuccess) {
        err = "kv_disk: cudaMalloc dev_ctl failed";
        cleanup_on_fail();
        return false;
    }
    actual_bytes_.vram += sizeof(KvDiskDevCtl);

    const size_t flush_buf_bytes = (size_t) kFlushBatchBlocks * (size_t) page_bytes_;
    h_flush_buf_ = static_cast<uint8_t*>(platform::DirectFile::alloc_aligned(flush_buf_bytes));
    if (h_flush_buf_ != nullptr) actual_bytes_.pageable += flush_buf_bytes;
    if (h_flush_buf_ == nullptr) {
        err = "kv_disk: aligned I/O buffer allocation failed";
        cleanup_on_fail();
        return false;
    }

    if (fmt != kKvQ4 && !init_prefetch(err)) {
        cleanup_on_fail();
        return false;
    }
    miss_scratch_.reserve((size_t) staging_blocks_);
    run_scratch_.reserve((size_t) staging_blocks_);

    layers_.assign((size_t) n_layers_, LayerState{});
    if (fmt == kKvQ4) {
        const int snapshot = PromptTier::number("BKV_SNAPSHOT", 0, 2);
        // The 256K profile has 65536 pages. Use the same whole-page
        // host partition when explicitly running the three-tier snapshot.
        if (snapshot && (max_blocks_ >= 131072 || (max_blocks_ == 65536 && snapshot == 2))) {
            const int mib = PromptTier::number("BKV_HOST_MIB", 0, 24576);
            const int slots = PromptTier::number("BKV_BAND_SLOTS", 1, 16);
            if (slots <= disk_slot_ || (mib && (PromptTier::number("V2_PAGES", 0, 32) ||
                                             PromptTier::number("KV_BULK_MIB", 0, 1024)))) {
                err="invalid mapped KV partition"; cleanup_on_fail(); return false;
            }
            // Reserve whole pages per layer, rounded down to the host mapping
            // granularity. Never allocate capacity for another slot by mistake.
            hot_pages_ = std::min<int64_t>(max_blocks_, (mib / slots / n_layers_ / 2) * 2048);
            if (hot_pages_) {
                const uint64_t bytes=uint64_t(hot_pages_)*n_layers_*1024;
                if (PromptTier::number("BKV_HOST_GROW", 0, 1)) {
                    const auto grain = core::vmm::host_granularity();
                    const uint64_t plane = uint64_t(hot_pages_) * 1024;
                    if (!grain || plane % grain || slots != 12 || n_layers_ != 10 || max_blocks_ != 65536 ||
                        PromptTier::number("BKV_REQUIRED_SLOTS", 0, 16) != 12 ||
                        PromptTier::number("BKV_ELASTIC_INDEX", 0, 1) != 1 || !core::vmm::supported()) {
                        err = "elastic KV prefix requires the 256K TP2 host VMM profile";
                        cleanup_on_fail();
                        return false;
                    }
                    hot_codes_ = core::vmm::reserve(bytes, grain);
                    if (!hot_codes_) {
                        err = "could not reserve addresses for the TP2 host prefix";
                        cleanup_on_fail();
                        return false;
                    }
                    prefix_planes_ = std::make_unique<PrefixPlanes>();
                    for (int j = 0; j < n_layers_; ++j) {
                        if (!prefix_planes_->layer[j].open_at(hot_codes_ + j * plane, plane, err, 1, true)) {
                            cleanup_on_fail();
                            return false;
                        }
                    }
                } else {
                    if (platform::available_memory() < bytes + (3584ull<<20)) {
                        err="insufficient host memory for KV partition"; cleanup_on_fail(); return false;
                    }
                    hot_codes_=core::vmm::alloc_host(bytes,mapped_bytes_,false);
                    if (!hot_codes_) {
                        err="cannot map KV prefix"; cleanup_on_fail(); return false;
                    }
                    actual_bytes_.pinned+=mapped_bytes_;
                }
            }
            basalt::log::info("basalt", "KV_PARTITION slot=%d pages=%lld mapped=%llu spill_pages=%lld",
                disk_slot_,(long long)hot_pages_,(unsigned long long)mapped_bytes_,(long long)(max_blocks_-hot_pages_));
        }
        v2_begin(d_doorbell_,v2_scratch_fd,n_layers_,max_blocks_,page_bytes_,resident_blocks,disk_slot_,hot_codes_,int(hot_pages_),this);
        if(page_bytes_==1024) add_ahead(d_doorbell_,v2_scratch_fd,disk_slot_*int(max_blocks_),int(max_blocks_));
    }
    error_latched_.store(false, std::memory_order_relaxed);
    stop_requested_.store(false, std::memory_order_relaxed);
    initialized_.store(true, std::memory_order_release);

    worker_ = std::thread(&KvDiskBacking::worker_loop, this);
    return true;
}

// Both cards and the owner of the read-only prompt view are quiescent.
// Drop clean replicas before taking memory away from a live FP32 index.
// Authoritative per-slot RAM prefixes, scales and SSD pages never move.
void detach_prompt(const void*);
bool KvDiskBacking::trim_prompt(std::string& err) {
    auto p=find_ahead(d_doorbell_);
    if (!p || !p->prompt.buf || p->prompt.bands) return true;
    auto& w=p->prompt;
    int dev=-1;
    if (cudaGetDevice(&dev)!=cudaSuccess || dev!=w.rank) {
        err="unexpected rank while reducing the prompt window";return false;
    }
    p->discard();
    detach_prompt(d_doorbell_);
    if (cudaFreeHost(w.buf)!=cudaSuccess) {
        err="cannot release prompt replicas";return false;
    }
    const int old=w.layers;
    w.buf=w.mapped=nullptr;
    w.history=PromptLease{};
    w.planes=w.layers=0;
    // The last two planes are also replicas. Release them on a later
    // pressure event instead of denying a slot or swapping out the host.
    if (old>2) w.open(dev,int(max_blocks_),2);
    std::fprintf(stderr,"PROMPT_TRIM rank=%d from=%d to=%d slot=%d\n",dev,old,w.layers,disk_slot_);
    return true;
}

// Both a live session destructor and the final TP peer drain retire
// their pool. Report and free the mapping at this common boundary.
void KvDiskBacking::retire_prefix(int rank) {
    if (!hot_codes_) return;
    const auto c=counters();
    basalt::log::info("basalt","KV_PLACEMENT slot=%d rank=%d ram_writes=%llu file_writes=%llu",
        disk_slot_,rank,(unsigned long long)ram_writes_,(unsigned long long)c.disk_writes);
    if (prefix_planes_) {
        prefix_planes_.reset();
        core::vmm::release_range(hot_codes_, uint64_t(hot_pages_) * n_layers_ * 1024);
    } else {
        core::vmm::free_host(hot_codes_,mapped_bytes_);
    }
    actual_bytes_.pinned -= mapped_bytes_;
    hot_codes_=nullptr; hot_pages_=0; mapped_bytes_=ram_writes_=0;
}

void KvDiskBacking::release() {
    {
        std::string ignored;
        (void) wait_async_flush(ignored);
    }
    if (initialized_.exchange(false, std::memory_order_acq_rel)) {
        stop_requested_.store(true, std::memory_order_release);
        file_.wake();
        drain_cv_.notify_all();
        if (worker_.joinable()) worker_.join();
    } else if (worker_.joinable()) {
        stop_requested_.store(true, std::memory_order_release);
        file_.wake();
        drain_cv_.notify_all();
        worker_.join();
    }
    drain_pending_.store(false, std::memory_order_relaxed);

    if (fmt_ == kKvQ4) {
        v2_end(d_doorbell_);
        retire_prefix(-1);
    }
    file_.close();
    file_path_.clear();

    release_prefetch();

    platform::DirectFile::free_aligned(h_flush_buf_);
    h_flush_buf_ = nullptr;

    if (d_ring_blocks_ != nullptr) {
        cudaFree(d_ring_blocks_);
        d_ring_blocks_ = nullptr;
    }
    if (d_ring_slots_ != nullptr) {
        cudaFree(d_ring_slots_);
        d_ring_slots_ = nullptr;
    }
    if (d_dev_ctl_ != nullptr) {
        cudaFree(d_dev_ctl_);
        d_dev_ctl_ = nullptr;
    }

    free_mapped(h_doorbell_, d_doorbell_);
    free_mapped(h_miss_blocks_, d_miss_blocks_);
    free_mapped(h_miss_slots_, d_miss_slots_);
    free_direct_mapped(h_stage_codes_, d_stage_codes_);
    free_mapped(h_stage_scales_, d_stage_scales_);
    free_mapped(h_flushed_blocks_, d_flushed_blocks_);

    layers_.clear();
    miss_scratch_.clear();
    miss_scratch_.shrink_to_fit();
    run_scratch_.clear();
    run_scratch_.shrink_to_fit();
    actual_bytes_ = KvDiskBytes{};
    registered_ring_bytes_ = 0;
    n_layers_ = 0;
    max_blocks_ = 0;
    ring_blocks_ = 0;
    staging_blocks_ = 0;
}

void KvDiskBacking::publish_flushed(int layer, int64_t blocks) {
    if(fmt_ == kKvQ4 && blocks<layers_[(size_t)layer].flushed_blocks && d_doorbell_) {
        miss_drop(d_doorbell_,nullptr);
        if(auto pipe=find_ahead(d_doorbell_))pipe->prompt.history.trim(d_doorbell_,layer,blocks);
    }
    layers_[(size_t) layer].flushed_blocks = blocks;
    if (h_flushed_blocks_ != nullptr) {
        std::atomic_thread_fence(std::memory_order_release);
        h_flushed_blocks_[layer] = blocks;
    }
}

bool KvDiskBacking::register_layer(int layer, int8_t* ring_k, int8_t* ring_v, uint16_t* ring_ks, uint16_t* ring_vs,
                                   std::string& err) {
    if (!initialized_.load(std::memory_order_acquire) || layer < 0 || layer >= n_layers_) {
        err = "kv_disk: invalid layer index for register_layer";
        return false;
    }
    if (ring_k == nullptr || ring_v == nullptr) {
        err = "kv_disk: null host ring pointer";
        return false;
    }
    if (half_scale_elems_ > 0 && (ring_ks == nullptr || ring_vs == nullptr)) {
        err = "kv_disk: null host ring scale pointer";
        return false;
    }
    LayerState& L = layers_[(size_t) layer];
    L.ring_k = ring_k;
    L.ring_v = ring_v;
    L.ring_ks = ring_ks;
    L.ring_vs = ring_vs;
    if (L.registered) {
        actual_bytes_.pageable -= (uint64_t) (L.h_k_scale.size() + L.h_v_scale.size()) * sizeof(uint16_t);
        registered_ring_bytes_ -= (uint64_t) ring_blocks_ * ((uint64_t) page_bytes_ + 2ull * (uint64_t) half_scale_bytes_);
    }
    L.h_k_scale.assign((size_t) max_blocks_ * (size_t) half_scale_elems_, 0);
    L.h_v_scale.assign((size_t) max_blocks_ * (size_t) half_scale_elems_, 0);
    actual_bytes_.pageable += (uint64_t) (L.h_k_scale.size() + L.h_v_scale.size()) * sizeof(uint16_t);
    registered_ring_bytes_ += (uint64_t) ring_blocks_ * ((uint64_t) page_bytes_ + 2ull * (uint64_t) half_scale_bytes_);
    publish_flushed(layer, 0);
    if (fmt_ == kKvQ4) v2_scales(d_doorbell_, layer, L.h_k_scale.data(), L.h_v_scale.data(),L.h_k_scale.size()*sizeof(uint16_t));
    L.registered = true;
    return true;
}

uint64_t KvDiskBacking::file_offset(int layer, int64_t block_id) const {
    if (fmt_ != kKvQ4) return uint64_t(layer * max_blocks_ + block_id) * page_bytes_;
    // Fixed layer extents within a bounded per-rank FD. A second slot can
    // never address the first slot's sector range through this layout.
    if (layer < 0 || layer >= n_layers_ || block_id < 0 || block_id >= max_blocks_) std::abort();
    return uint64_t(layer * (kvwin::capacity()/10240) + disk_slot_ * max_blocks_ + block_id) * page_bytes_;
}

bool KvDiskBacking::flush_committed(int layer, int64_t upto_blocks, std::string& err) {
    if (!wait_async_flush(err)) return false;
    if (!initialized_.load(std::memory_order_acquire) || layer < 0 || layer >= n_layers_) {
        err = "kv_disk: invalid layer in flush_committed";
        return false;
    }
    LayerState& L = layers_[(size_t) layer];
    if (!L.registered) {
        err = "kv_disk: unregistered layer in flush_committed";
        return false;
    }
    if (upto_blocks <= L.flushed_blocks) return true;
    if(auto p=find_ahead(d_doorbell_);p&&p->layer==layer) p->discard();
    if (upto_blocks > max_blocks_) {
        err = "kv_disk: upto_blocks exceeds max_blocks";
        latch_error(err);
        return false;
    }
    const int64_t pending = upto_blocks - L.flushed_blocks;
    if (pending > ring_blocks_) {
        err = "kv_disk: un-flushed ring blocks wrapped before flush";
        latch_error(err);
        return false;
    }

    int64_t cur = L.flushed_blocks;
    while (cur < upto_blocks) {
        const int64_t n = std::min<int64_t>(kFlushBatchBlocks, upto_blocks - cur);
        for (int64_t i = 0; i < n; ++i) {
            const int64_t blk = cur + i;
            const int64_t slot = blk % ring_blocks_;
            uint8_t* dst = h_flush_buf_ + (size_t) i * page_bytes_;
            std::memcpy(dst, L.ring_k + (size_t) slot * (size_t) half_code_bytes_, (size_t) half_code_bytes_);
            std::memcpy(dst + half_code_bytes_, L.ring_v + (size_t) slot * (size_t) half_code_bytes_,
                        (size_t) half_code_bytes_);
            if (half_scale_elems_ > 0) {
                std::memcpy(L.h_k_scale.data() + (size_t) blk * (size_t) half_scale_elems_,
                            L.ring_ks + (size_t) slot * (size_t) half_scale_elems_, (size_t) half_scale_bytes_);
                std::memcpy(L.h_v_scale.data() + (size_t) blk * (size_t) half_scale_elems_,
                            L.ring_vs + (size_t) slot * (size_t) half_scale_elems_, (size_t) half_scale_bytes_);
            }
        }
        const int64_t ram = std::clamp<int64_t>(hot_pages_-cur, 0, n);
        if (ram) {
            std::memcpy(hot_at(layer,cur),h_flush_buf_,ram*page_bytes_);
            ram_writes_+=ram;
        }
        if (n > ram && !(fmt_ == kKvQ4
                ? v2_write_tail(d_doorbell_, h_flush_buf_ + ram * page_bytes_, n - ram, file_offset(layer, cur + ram), err)
                : file_.write_all(file_offset(layer, cur), h_flush_buf_, (uint32_t) (n * page_bytes_), err))) {
            latch_error(err);
            return false;
        }
        if(fmt_ == kKvQ4) if(auto* hot=nn_host(d_doorbell_,layer))
            std::memcpy(hot+(cur)*page_bytes_,h_flush_buf_,n*page_bytes_);
        {
            std::lock_guard<std::mutex> lk(cnt_mu_);
            counters_.disk_writes += (uint64_t)(n-ram);
            counters_.bytes_written += (uint64_t)(n-ram) * page_bytes_;
            counters_.write_batches += n>ram;
        }
        cur += n;
    }

    publish_flushed(layer, upto_blocks);
    return true;
}

bool KvDiskBacking::flush_all_layers(int64_t upto_blocks, std::string& err, int64_t min_batch) {
    for (int l = 0; l < n_layers_; ++l) {
        if (!layers_[(size_t) l].registered) continue;
        if (upto_blocks - layers_[(size_t) l].flushed_blocks < min_batch) continue;
        if (!flush_committed(l, upto_blocks, err)) return false;
    }
    return true;
}

bool KvDiskBacking::write_staged_blocks(int layer, int64_t blk0, int64_t n, std::string& err) {
    LayerState& L = layers_[(size_t) layer];
    if (half_scale_elems_ > 0) {
        for (int64_t i = 0; i < n; ++i) {
            const int64_t blk = blk0 + i;
            std::memcpy(L.h_k_scale.data() + (size_t) blk * (size_t) half_scale_elems_,
                        h_stage_scales_ + (size_t) i * 2 * (size_t) half_scale_elems_, (size_t) half_scale_bytes_);
            std::memcpy(L.h_v_scale.data() + (size_t) blk * (size_t) half_scale_elems_,
                        h_stage_scales_ + ((size_t) i * 2 + 1) * (size_t) half_scale_elems_, (size_t) half_scale_bytes_);
        }
    }
    if (!file_.write_all(file_offset(layer, blk0), h_stage_codes_, (uint32_t) (n * page_bytes_), err)) {
        latch_error(err);
        return false;
    }
    {
        std::lock_guard<std::mutex> lk(cnt_mu_);
        counters_.disk_writes += (uint64_t) n;
        counters_.bytes_written += (uint64_t) n * page_bytes_;
        counters_.write_batches += 1;
    }
    return true;
}

bool KvDiskBacking::wait_async_flush(std::string& err) {
    if (!async_flush_fut_.valid()) return true;
    const bool ok = async_flush_fut_.get();
    if (!ok && err.empty()) err = async_flush_err_;
    async_flush_err_.clear();
    return ok;
}

bool KvDiskBacking::begin_flush_from_stage(int layer, const QsaAttnPools& stage, int64_t b0, int64_t count,
                                           void* compute_stream, void* copy_stream, void* ready_ev, void* pack_ev,
                                           std::string& err) {
    if (!wait_async_flush(err)) return false;
    if (count <= 0) return true;
    if (!initialized_.load(std::memory_order_acquire) || layer < 0 || layer >= n_layers_ ||
        !layers_[(size_t) layer].registered || b0 < 0 || b0 + count > max_blocks_) {
        err = "kv_disk: invalid layer or range in begin_flush_from_stage";
        return false;
    }
    auto* const cs = static_cast<cudaStream_t>(compute_stream);
    auto* const copy_s = static_cast<cudaStream_t>(copy_stream);
    auto* const rev = static_cast<cudaEvent_t>(ready_ev);
    auto* const pev = static_cast<cudaEvent_t>(pack_ev);
    if (cs == nullptr || copy_s == nullptr || rev == nullptr || pev == nullptr) {
        err = "kv_disk: null stream or event in begin_flush_from_stage";
        return false;
    }
    if (cudaEventRecord(rev, cs) != cudaSuccess || cudaStreamWaitEvent(copy_s, rev, 0) != cudaSuccess) {
        err = std::string("kv_disk: ordering async stage flush: ") + cudaGetErrorString(cudaGetLastError());
        latch_error(err);
        return false;
    }
    const KvDiskDev dev = dev_for_layer(layer);
    int64_t off = 0;
    while (off + staging_blocks_ < count) {
        const int64_t n = staging_blocks_;
        kv_disk_pack_from_stage(stage, b0 + off, n, dev, copy_s);
        const cudaError_t se = cudaStreamSynchronize(copy_s);
        if (se != cudaSuccess) {
            err = std::string("kv_disk: async stage pack sync: ") + cudaGetErrorString(se);
            latch_error(err);
            return false;
        }
        if (!write_staged_blocks(layer, b0 + off, n, err)) return false;
        publish_flushed(layer, b0 + off + n);
        off += n;
    }

    const int64_t blk0 = b0 + off;
    const int64_t n = count - off;
    kv_disk_pack_from_stage(stage, blk0, n, dev, copy_s);
    if (cudaEventRecord(pev, copy_s) != cudaSuccess) {
        err = std::string("kv_disk: recording async stage pack: ") + cudaGetErrorString(cudaGetLastError());
        latch_error(err);
        return false;
    }
    int cuda_dev = -1;
    (void) cudaGetDevice(&cuda_dev);
    async_flush_err_.clear();
    async_flush_fut_ = std::async(std::launch::async, [this, cuda_dev, layer, blk0, n, pev]() -> bool {
        if (cuda_dev >= 0) (void) cudaSetDevice(cuda_dev);
        const cudaError_t se = cudaEventSynchronize(pev);
        if (se != cudaSuccess) {
            async_flush_err_ = std::string("kv_disk: async stage pack wait: ") + cudaGetErrorString(se);
            latch_error(async_flush_err_);
            return false;
        }
        if (!write_staged_blocks(layer, blk0, n, async_flush_err_)) return false;
        publish_flushed(layer, blk0 + n);
        return true;
    });
    return true;
}

bool KvDiskBacking::flush_from_stage(int layer, const QsaAttnPools& stage, int64_t b0, int64_t count, void* stream,
                                     std::string& err) {
    if (!wait_async_flush(err)) return false;
    if (count <= 0) return true;
    if (!initialized_.load(std::memory_order_acquire) || layer < 0 || layer >= n_layers_) {
        err = "kv_disk: invalid layer in flush_from_stage";
        return false;
    }
    LayerState& L = layers_[(size_t) layer];
    if (!L.registered || b0 < 0 || b0 + count > max_blocks_) {
        err = "kv_disk: invalid range in flush_from_stage";
        return false;
    }

    const KvDiskDev dev = dev_for_layer(layer);
    int64_t off = 0;
    if (fmt_ != kKvQ4) {
        while (off < count) {
            const int64_t n = std::min<int64_t>(staging_blocks_, count - off);
            kv_disk_pack_from_stage(stage, off, n, dev, stream);
            const cudaError_t se = cudaStreamSynchronize(static_cast<cudaStream_t>(stream));
            if (se != cudaSuccess) {
                err = std::string("kv_disk: stage pack sync: ") + cudaGetErrorString(se);
                latch_error(err);
                return false;
            }
            if (!write_staged_blocks(layer, b0 + off, n, err)) return false;
            off += n;
        }

        publish_flushed(layer, b0 + count);
        return true;
    }
    if(auto p=find_ahead(d_doorbell_)) {
        if(p->layer==layer)p->discard();
        // This stream is drained by v2_write_stage before the caller can
        // start another prefill. Mirror only committed whole prompt pages.
        if(!p->prompt.append(d_doorbell_,disk_slot_,layer,stage,b0,count,stream)) {
            err="kv_disk: prompt mirror copy failed";latch_error(err);return false;
        }
    }
    while (off < count) {
        const int64_t first=b0+off;
        const int64_t extent=std::min<int64_t>(staging_blocks_, count-off);
        const int64_t ram=std::clamp<int64_t>(hot_pages_-first, 0, extent);
        const int64_t n=ram ? ram : extent;
        if (ram) {
            auto part=dev;
            part.stage_codes=hot_at(layer,first);
            kv_disk_pack_from_stage(stage,off,n,part,stream);
            if (cudaStreamSynchronize(static_cast<cudaStream_t>(stream))!=cudaSuccess) {
                err="mapped KV prefix pack failed";latch_error(err);return false;
            }
            ram_writes_+=ram;
        } else if (!v2_write_stage(d_doorbell_,stage,off,n,dev,file_offset(layer,b0+off),stream,err)) {
            latch_error(err);return false;
        }

        if (half_scale_elems_ > 0) {
            for (int64_t i = 0; i < n; ++i) {
                const int64_t blk = b0 + off + i;
                std::memcpy(L.h_k_scale.data() + (size_t) blk * (size_t) half_scale_elems_,
                            h_stage_scales_ + (size_t) i * 2 * (size_t) half_scale_elems_, (size_t) half_scale_bytes_);
                std::memcpy(L.h_v_scale.data() + (size_t) blk * (size_t) half_scale_elems_,
                            h_stage_scales_ + ((size_t) i * 2 + 1) * (size_t) half_scale_elems_, (size_t) half_scale_bytes_);
            }
        }

        {
            std::lock_guard<std::mutex> lk(cnt_mu_);
            counters_.disk_writes += (uint64_t)(n-ram);
            counters_.bytes_written += (uint64_t)(n-ram) * page_bytes_;
            counters_.write_batches += n>ram;
        }
        off += n;
    }

    publish_flushed(layer, b0 + count);
    return true;
}

bool KvDiskBacking::has_prompt_prefix(int layer, int64_t blocks) const {
    if (layer < 0 || layer >= n_layers_ || blocks <= 0 || blocks > max_blocks_ ||
        blocks > layers_[layer].flushed_blocks) return false;
    auto pipe = find_ahead(d_doorbell_);
    if (!pipe || layer >= pipe->prompt.layers) return false;
    const auto& lease = pipe->prompt.history;
    return lease.writer == disk_slot_ && lease.covers(d_doorbell_, layer, blocks);
}

bool KvDiskBacking::stage_to_device(int layer, const QsaAttnPools& stage, int64_t n_blocks, void* stream,
                                    std::string& err, int64_t first_block) {
    if (!wait_async_flush(err)) return false;
    if (fmt_ != kKvQ4) drain_prefetch();
    if (n_blocks <= first_block) return true;
    if (!initialized_.load(std::memory_order_acquire) || layer < 0 || layer >= n_layers_) {
        err = "kv_disk: invalid layer in stage_to_device";
        return false;
    }
    const LayerState& L = layers_[(size_t) layer];
    if (!L.registered || n_blocks > max_blocks_) {
        err = "kv_disk: invalid range in stage_to_device";
        return false;
    }

    const KvDiskDev dev = dev_for_layer(layer);
    const int64_t disk_end = std::min(n_blocks, L.flushed_blocks);
    if(auto p=find_ahead(d_doorbell_); p && !first_block && disk_end==n_blocks && disk_end>0 && (!hot_pages_ || p->prompt.history.covers(d_doorbell_,layer,n_blocks))){
        if(p->prompt.history.covers(d_doorbell_,layer,n_blocks)) {
            if(p->layer==layer)p->discard();
            int first=layer<p->prompt.bands?0:p->prompt.history.offset(d_doorbell_);
            if(!p->prompt.transfer(false,disk_slot_,layer,stage,first,int(n_blocks),stream)){
                err="kv_disk: prompt staging failed";latch_error(err);return false;
            }
            p->prompt.served+=n_blocks;
            return true;
        }
        if(nn_host(d_doorbell_,layer)){
            nn_stage(d_doorbell_,layer,stage,int(n_blocks),stream);
        }else if(!p->get(layer,int(n_blocks),L.h_k_scale.data(),L.h_v_scale.data(),stage,dev,stream,err)){
            latch_error(err);return false;
        }
        if(layer+1<n_layers_ && !nn_host(d_doorbell_,layer+1) &&
           !p->prompt.history.covers(d_doorbell_,layer+1,n_blocks)){
            const auto& nxt=layers_[layer+1];
            if(nxt.registered && nxt.flushed_blocks>=n_blocks){
                const int n=std::min<int>(n_blocks,p->window);
                p->start(layer+1,0,n,nxt.h_k_scale.data(),nxt.h_v_scale.data());
                p->pref+=n;
            }
        }
        {
            std::lock_guard<std::mutex> lock(cnt_mu_);
            if(nn_host(d_doorbell_,layer))return true;
            counters_.disk_reads+=n_blocks;
            counters_.bytes_read+=n_blocks*page_bytes_;
            counters_.read_batches+=(n_blocks+Ahead::Chunk-1)/Ahead::Chunk;
        }
        return true;
    }
    int64_t off = first_block;
    while (off < disk_end) {
        const int64_t n = std::min<int64_t>(staging_blocks_, disk_end - off);
        const int64_t ram=std::clamp<int64_t>(hot_pages_-off,0,n);
        if (ram) std::memcpy(h_stage_codes_,hot_at(layer,off),ram*page_bytes_);
        if (n>ram && !file_.read_all(file_offset(layer,off+ram), h_stage_codes_+ram*page_bytes_, (uint32_t)((n-ram)*page_bytes_),err)) {
            latch_error(err);
            return false;
        }
        if (half_scale_elems_ > 0) {
            for (int64_t i = 0; i < n; ++i) {
                const int64_t blk = off + i;
                std::memcpy(h_stage_scales_ + (size_t) i * 2 * (size_t) half_scale_elems_,
                            L.h_k_scale.data() + (size_t) blk * (size_t) half_scale_elems_, (size_t) half_scale_bytes_);
                std::memcpy(h_stage_scales_ + ((size_t) i * 2 + 1) * (size_t) half_scale_elems_,
                            L.h_v_scale.data() + (size_t) blk * (size_t) half_scale_elems_, (size_t) half_scale_bytes_);
            }
        }
        kv_disk_unpack_to_stage(stage, off, n, dev, stream);
        const cudaError_t se = cudaStreamSynchronize(static_cast<cudaStream_t>(stream));
        if (se != cudaSuccess) {
            err = std::string("kv_disk: stage unpack sync: ") + cudaGetErrorString(se);
            latch_error(err);
            return false;
        }
        {
            std::lock_guard<std::mutex> lk(cnt_mu_);
            counters_.disk_reads += (uint64_t)(n-ram);
            counters_.bytes_read += (uint64_t)(n-ram) * page_bytes_;
            counters_.read_batches += 1;
        }
        off += n;
    }

    while (off < n_blocks) {
        const int64_t n = std::min<int64_t>(staging_blocks_, n_blocks - off);
        for (int64_t i = 0; i < n; ++i) {
            const int64_t blk = off + i;
            const int64_t slot = blk % ring_blocks_;
            uint8_t* dst = h_stage_codes_ + (size_t) i * page_bytes_;
            std::memcpy(dst, L.ring_k + (size_t) slot * (size_t) half_code_bytes_, (size_t) half_code_bytes_);
            std::memcpy(dst + half_code_bytes_, L.ring_v + (size_t) slot * (size_t) half_code_bytes_,
                        (size_t) half_code_bytes_);
            if (half_scale_elems_ > 0) {
                std::memcpy(h_stage_scales_ + (size_t) i * 2 * (size_t) half_scale_elems_,
                            L.ring_ks + (size_t) slot * (size_t) half_scale_elems_, (size_t) half_scale_bytes_);
                std::memcpy(h_stage_scales_ + ((size_t) i * 2 + 1) * (size_t) half_scale_elems_,
                            L.ring_vs + (size_t) slot * (size_t) half_scale_elems_, (size_t) half_scale_bytes_);
            }
        }
        kv_disk_unpack_to_stage(stage, off, n, dev, stream);
        const cudaError_t se = cudaStreamSynchronize(static_cast<cudaStream_t>(stream));
        if (se != cudaSuccess) {
            err = std::string("kv_disk: ring stage unpack sync: ") + cudaGetErrorString(se);
            latch_error(err);
            return false;
        }
        off += n;
    }
    return true;
}

bool KvDiskBacking::stage_selected(int layer, const QsaAttnPools& stage, const QsaAttnPools& resident,
                                   int64_t n_blocks, int64_t rows, int64_t cap, const int32_t* ids,
                                   const int32_t* steps, uint32_t* block_mask, void* stream, std::string& err) {
    if (!wait_async_flush(err)) return false;
    if (fmt_ != kKvQ4) drain_prefetch();
    if (n_blocks <= 0) return true;
    if (!initialized_.load(std::memory_order_acquire) || layer < 0 || layer >= n_layers_ ||
        !layers_[(size_t) layer].registered || n_blocks > layers_[(size_t) layer].flushed_blocks) {
        err = "kv_disk: invalid layer or range in stage_selected";
        return false;
    }
    // after a failed request the resident map can name slots whose data never arrived
    if (has_error()) {
        err = "kv_disk: an earlier request failed: " + last_error();
        return false;
    }
    const auto cs = static_cast<cudaStream_t>(stream);
    auto sync = [&](const char* what) {
        const cudaError_t e = cudaStreamSynchronize(cs);
        if (e == cudaSuccess) return true;
        err = std::string("kv_disk: ") + what + ": " + cudaGetErrorString(e);
        latch_error(err);
        return false;
    };
    std::vector<uint32_t> mask((size_t) ((n_blocks + 31) / 32));
    if (!kv_disk_select_blocks(stage, resident, shapes_, n_blocks, rows, cap, ids, steps, block_mask, stream, fmt_) ||
        cudaMemcpyAsync(mask.data(), block_mask, mask.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost, cs) != cudaSuccess) {
        err = "kv_disk: selecting the blocks to read";
        latch_error(err);
        return false;
    }
    if (!sync("selected blocks sync")) return false;

    const KvDiskDev dev = dev_for_layer(layer);
    int64_t n = 0;
    auto load = [&]() {
        handle_read_batch((uint32_t) layer, (uint32_t) n);
        if (has_error()) {
            err = last_error();
            return false;
        }
        kv_disk_unpack_selected(stage, n, dev, stream);
        n = 0;
        return sync("selected unpack sync");   // the next batch reuses the staging buffers
    };
    int64_t next = 0;   // the block after the last one listed
    for (size_t w = 0; w < mask.size(); ++w)
        for (uint32_t bits = mask[w]; bits != 0; bits &= bits - 1) {
            const int64_t block = (int64_t) w * 32 + std::countr_zero(bits);
            // the blocks of a short gap are read too: one longer read costs less than two
            if (next == 0 || block - next > kKvDiskMaxGapBlocks) next = block;
            for (; next <= block; ++next) {
                h_miss_blocks_[n] = h_miss_slots_[n] = (int32_t) next;
                if (++n == staging_blocks_ && !load()) return false;
            }
        }
    return n == 0 || load();
}

bool KvDiskBacking::copy_tail_block_to_ring(int layer, const QsaAttnPools& stage, int64_t block_id, void* stream,
                                            std::string& err) {
    if (!wait_async_flush(err)) return false;
    if (!initialized_.load(std::memory_order_acquire) || layer < 0 || layer >= n_layers_) {
        err = "kv_disk: invalid layer in copy_tail_block_to_ring";
        return false;
    }
    const LayerState& L = layers_[(size_t) layer];
    if (!L.registered || block_id < 0 || block_id >= max_blocks_) {
        err = "kv_disk: invalid block in copy_tail_block_to_ring";
        return false;
    }
    const KvDiskDev dev = dev_for_layer(layer);
    kv_disk_pack_from_stage(stage, block_id, 1, dev, stream);
    const cudaError_t se = cudaStreamSynchronize(static_cast<cudaStream_t>(stream));
    if (se != cudaSuccess) {
        err = std::string("kv_disk: tail pack sync: ") + cudaGetErrorString(se);
        latch_error(err);
        return false;
    }
    const int64_t slot = block_id % ring_blocks_;
    std::memcpy(L.ring_k + (size_t) slot * (size_t) half_code_bytes_, h_stage_codes_, (size_t) half_code_bytes_);
    std::memcpy(L.ring_v + (size_t) slot * (size_t) half_code_bytes_, h_stage_codes_ + half_code_bytes_,
                (size_t) half_code_bytes_);
    if (half_scale_elems_ > 0) {
        std::memcpy(L.ring_ks + (size_t) slot * (size_t) half_scale_elems_, h_stage_scales_, (size_t) half_scale_bytes_);
        std::memcpy(L.ring_vs + (size_t) slot * (size_t) half_scale_elems_, h_stage_scales_ + half_scale_elems_,
                    (size_t) half_scale_bytes_);
    }
    return true;
}

bool KvDiskBacking::prepare_decode_pos(int64_t pos, int64_t page_size, bool& rewound, std::string& err) {
    if (!wait_async_flush(err)) return false;
    if (fmt_ != kKvQ4) drain_prefetch();
    rewound = false;
    if (!initialized_.load(std::memory_order_acquire) || pos < 0 || page_size <= 0) return true;
    const int64_t blk = pos / page_size;
    const bool partial = (pos % page_size) != 0;
    for (int l = 0; l < n_layers_; ++l) {
        LayerState& L = layers_[(size_t) l];
        if (!L.registered || blk >= L.flushed_blocks) continue;
        rewound = true;
        if (partial) {
            if (blk<hot_pages_) std::memcpy(h_flush_buf_,hot_at(l,blk),page_bytes_);
            else if (!file_.read_all(file_offset(l, blk), h_flush_buf_, (uint32_t) page_bytes_, err)) {
                latch_error(err);
                return false;
            }
            const int64_t slot = blk % ring_blocks_;
            std::memcpy(L.ring_k + (size_t) slot * (size_t) half_code_bytes_, h_flush_buf_, (size_t) half_code_bytes_);
            std::memcpy(L.ring_v + (size_t) slot * (size_t) half_code_bytes_, h_flush_buf_ + half_code_bytes_,
                        (size_t) half_code_bytes_);
            if (half_scale_elems_ > 0) {
                std::memcpy(L.ring_ks + (size_t) slot * (size_t) half_scale_elems_,
                            L.h_k_scale.data() + (size_t) blk * (size_t) half_scale_elems_, (size_t) half_scale_bytes_);
                std::memcpy(L.ring_vs + (size_t) slot * (size_t) half_scale_elems_,
                            L.h_v_scale.data() + (size_t) blk * (size_t) half_scale_elems_, (size_t) half_scale_bytes_);
            }
            std::lock_guard<std::mutex> lk(cnt_mu_);
            counters_.disk_reads += 1;
            counters_.bytes_read += (uint64_t) page_bytes_;
            counters_.read_batches += 1;
        }
        publish_flushed(l, blk);
    }
    return true;
}

void KvDiskBacking::reset_state() {
    if(auto p=find_ahead(d_doorbell_)) p->discard();
    {
        std::string ignored;
        (void) wait_async_flush(ignored);
    }
    if (fmt_ != kKvQ4) drain_prefetch();
    error_latched_.store(false, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(err_mu_);
        last_error_.clear();
    }
    if (h_doorbell_ != nullptr) {
        h_doorbell_->active_seq = 0;
        h_doorbell_->miss_count = 0;
        h_doorbell_->ring_count = 0;
        h_doorbell_->failed = 0;
        h_doorbell_->pf_count = 0;
    }
    for (int l = 0; l < (int) layers_.size(); ++l) publish_flushed(l, 0);
    if (fmt_ != kKvQ4) reset_prefetch_device(-1, 0);
}

void KvDiskBacking::rewind_blocks(int layer, int64_t new_blocks) {
    if(auto p=find_ahead(d_doorbell_);p&&p->layer==layer) p->discard();
    {
        std::string ignored;
        (void) wait_async_flush(ignored);
    }
    if (layer >= 0 && layer < (int) layers_.size()) {
        if (fmt_ != kKvQ4) drain_prefetch();
        const int64_t clamped = std::min(layers_[(size_t) layer].flushed_blocks, std::max<int64_t>(0, new_blocks));
        publish_flushed(layer, clamped);
        if (fmt_ != kKvQ4) reset_prefetch_device(layer, (int32_t) clamped);
    }
}

KvDiskDev KvDiskBacking::dev_for_layer(int layer) const {
    KvDiskDev d{};
    d.doorbell = d_doorbell_;
    d.dev_ctl = d_dev_ctl_;
    d.miss_blocks = d_miss_blocks_;
    d.miss_slots = d_miss_slots_;
    d.ring_blocks = d_ring_blocks_;
    d.ring_slots = d_ring_slots_;
    d.stage_codes = d_stage_codes_;
    d.stage_scales = d_stage_scales_;
    d.max_blocks = max_blocks_;
    d.staging_blocks = staging_blocks_;
    d.flushed_blocks = (d_flushed_blocks_ != nullptr && layer >= 0 && layer < n_layers_) ? (d_flushed_blocks_ + layer) : nullptr;
    d.half_code_bytes = half_code_bytes_;
    d.half_scale_bytes = half_scale_bytes_;
    d.fmt = fmt_;
    return d;
}

int64_t KvDiskBacking::flushed_blocks(int layer) const {
    if (layer < 0 || layer >= (int) layers_.size()) return 0;
    return layers_[(size_t) layer].flushed_blocks;
}

bool KvDiskBacking::has_error() const {
    if (error_latched_.load(std::memory_order_acquire)) return true;
    return h_doorbell_ != nullptr && h_doorbell_->failed != 0;
}

std::string KvDiskBacking::last_error() const {
    std::lock_guard<std::mutex> lk(err_mu_);
    return last_error_;
}

KvDiskCounters KvDiskBacking::counters() const {
    std::lock_guard<std::mutex> lk(cnt_mu_);
    return counters_;
}

void KvDiskBacking::reset_counters() {
    std::lock_guard<std::mutex> lk(cnt_mu_);
    counters_ = KvDiskCounters{};
}

uint64_t KvDiskBacking::host_bytes() const {
    return actual_bytes_.pinned + actual_bytes_.pageable + registered_ring_bytes_;
}

KvDiskBytes KvDiskBacking::actual_bytes() const {
    return actual_bytes_;
}

bool KvDiskBacking::truncate_backing_for_test(uint64_t bytes, std::string& err) {
    return file_.truncate(bytes, err);
}

void KvDiskBacking::note_ring_copies(uint64_t n) {
    std::lock_guard<std::mutex> lk(cnt_mu_);
    counters_.ring_copies += n;
}

void KvDiskBacking::latch_error(const std::string& msg) {
    {
        std::lock_guard<std::mutex> lk(err_mu_);
        if (last_error_.empty()) last_error_ = msg;
    }
    error_latched_.store(true, std::memory_order_release);
    if (h_doorbell_ != nullptr) {
        h_doorbell_->failed = 1;
        std::atomic_thread_fence(std::memory_order_release);
    }
    basalt::log::error("basalt", "%s", msg.c_str());
}

void KvDiskBacking::worker_loop() {
    constexpr auto kYieldEvery = std::chrono::microseconds(50);
    constexpr auto kSpinBeforeSleep = std::chrono::milliseconds(200);
    uint64_t handled_seq = 0;
    uint64_t handled_pf_seq = 0;
    uint32_t idle_spins = 0;
    auto idle_since = std::chrono::steady_clock::now();
    auto yield_at = idle_since + kYieldEvery;
    while (!stop_requested_.load(std::memory_order_acquire)) {
        const uint64_t req = h_doorbell_->req_seq;
        if (req != handled_seq) {
            idle_spins = 0;
            std::atomic_thread_fence(std::memory_order_acquire);
            const uint32_t layer = h_doorbell_->layer;
            const uint32_t count = h_doorbell_->miss_count;
            const uint64_t pf_req = h_doorbell_->pf_req_seq;
            if (pf_req != handled_pf_seq && h_doorbell_->pf_layer == layer) handled_pf_seq = pf_req;
            handle_read_batch(layer, count);
            handled_seq = req;
            std::atomic_thread_fence(std::memory_order_release);
            h_doorbell_->done_seq = req;
            idle_since = std::chrono::steady_clock::now();
            yield_at = idle_since + kYieldEvery;
            continue;
        }
        const uint64_t pf_req = h_doorbell_->pf_req_seq;
        if (pf_req != handled_pf_seq) {
            idle_spins = 0;
            std::atomic_thread_fence(std::memory_order_acquire);
            const uint32_t pf_layer = h_doorbell_->pf_layer;
            const uint32_t pf_count = h_doorbell_->pf_count;
            handled_pf_seq = pf_req;
            handle_prefetch_request(pf_layer, pf_count);
            idle_since = std::chrono::steady_clock::now();
            yield_at = idle_since + kYieldEvery;
            continue;
        }
        if (pf_has_inflight()) {
            pump_prefetch_cqes(false);
            platform::cpu_relax();
            continue;
        }
        if (drain_pending_.load(std::memory_order_relaxed)) {
            std::unique_lock<std::mutex> lk(drain_mu_);
            if (drain_req_ > drain_ack_) {
                const uint64_t target = drain_req_;
                lk.unlock();
                handled_pf_seq = h_doorbell_->pf_req_seq;
                if (pf_has_inflight()) pump_prefetch_cqes(true);
                pf_.active_layer = -1;
                pf_.count = 0;
                {
                    std::lock_guard<std::mutex> lk2(drain_mu_);
                    drain_ack_ = target;
                    if (drain_ack_ >= drain_req_) drain_pending_.store(false, std::memory_order_release);
                }
                drain_cv_.notify_all();
                continue;
            }
            drain_pending_.store(false, std::memory_order_release);
        }
        platform::cpu_relax();
        if ((++idle_spins & 63u) != 0) continue;
        const auto now = std::chrono::steady_clock::now();
        if (now - idle_since < kSpinBeforeSleep) {
            if (now >= yield_at) {
                std::this_thread::yield();
                yield_at = now + kYieldEvery;
            }
        } else {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
    if (pf_has_inflight()) pump_prefetch_cqes(true);
    {
        std::lock_guard<std::mutex> lk(drain_mu_);
        drain_ack_ = drain_req_;
    }
    drain_cv_.notify_all();
}

void KvDiskBacking::handle_read_batch(uint32_t layer, uint32_t count) {
    if (fmt_ != kKvQ4) {
        resolve_with_prefetch(layer, count);
        return;
    }
    if (error_latched_.load(std::memory_order_acquire)) {
        h_doorbell_->failed = 1;
        return;
    }
    if (layer >= (uint32_t) n_layers_ || count == 0 || (int64_t) count > staging_blocks_) {
        latch_error("kv_disk: invalid read request metadata");
        return;
    }
    const LayerState& L = layers_[(size_t) layer];
    if (!L.registered) {
        latch_error("kv_disk: read requested for unregistered layer");
        return;
    }

    bool read_ok = true;
    std::string first_err;
    uint32_t next_run = 0;
    uint32_t scales_done = 0;
    uint32_t completed_runs = 0;
    std::string err;

    miss_scratch_.resize(count);
    int32_t prev_blk = -1;
    bool sorted = true;
    for (uint32_t i = 0; i < count; ++i) {
        const int32_t blk = h_miss_blocks_[i];
        if (blk < 0 || (int64_t) blk >= L.flushed_blocks) {
            latch_error("kv_disk: read requested for out-of-range or un-flushed block " + std::to_string(blk));
            return;
        }
        if (blk < prev_blk) sorted = false;
        prev_blk = blk;
        miss_scratch_[i] = ((uint64_t) (uint32_t) blk << 32) | (uint64_t) (uint32_t) h_miss_slots_[i];
    }
    if (!sorted) std::sort(miss_scratch_.begin(), miss_scratch_.end());

    run_scratch_.clear();
    while (scales_done < count && (miss_scratch_[scales_done]>>32)<uint64_t(hot_pages_)) {
        const auto i=scales_done++;
        const auto blk=miss_scratch_[i]>>32;
        std::memcpy(h_stage_codes_ + size_t(i)*1024,hot_at(layer,blk),1024);
        std::memcpy(h_stage_scales_ + size_t(i)*64,L.h_k_scale.data()+blk*32,64);
        std::memcpy(h_stage_scales_ + size_t(i)*64+32,L.h_v_scale.data()+blk*32,64);
        if (!sorted) h_miss_slots_[i]=int32_t(miss_scratch_[i]&0xffffffffull);
    }
    const uint32_t local=scales_done;
    for (uint32_t r = local; r < count;) {
        const int32_t start_blk = (int32_t) (miss_scratch_[r] >> 32);
        uint32_t len = 1;
        while (r + len < count && len < kMaxCoalesceBlocks &&
               (int32_t) (miss_scratch_[r + len] >> 32) == start_blk + (int32_t) len) {
            ++len;
        }
        run_scratch_.push_back(((uint64_t) r << 32) | (uint64_t) len);
        r += len;
    }
    const uint32_t n_runs = (uint32_t) run_scratch_.size();

    platform::ReadRequest reqs[kMaxReadInFlight];
    platform::Completion comps[128];

    while (completed_runs < n_runs) {
        if (read_ok && next_run < n_runs && (next_run - completed_runs) < kMaxReadInFlight) {
            const uint32_t room = kMaxReadInFlight - (next_run - completed_runs);
            const uint32_t want = std::min<uint32_t>(n_runs - next_run, room);
            for (uint32_t i = 0; i < want; ++i) {
                const uint32_t r_idx = next_run + i;
                const uint32_t start = (uint32_t) (run_scratch_[r_idx] >> 32);
                const uint32_t n_blks = (uint32_t) (run_scratch_[r_idx] & 0xFFFFFFFFull);
                const int32_t blk0 = (int32_t) (miss_scratch_[start] >> 32);
                reqs[i] = platform::ReadRequest{
                    file_offset((int) layer, blk0),
                    h_stage_codes_ + (size_t) start * page_bytes_,
                    n_blks * (uint32_t) page_bytes_,
                    (uint64_t) r_idx,
                };
            }
            const size_t n_acc = file_.submit_batch(reqs, want, err);
            next_run += (uint32_t) n_acc;
            if (n_acc < want) {
                read_ok = false;
                if (first_err.empty()) first_err = "kv_disk: DirectFile::submit_batch failed: " + err;
            }
        }

        const uint32_t scales_target = (next_run < n_runs) ? (uint32_t) (run_scratch_[next_run] >> 32) : count;
        if (scales_done < scales_target) {
            for (; scales_done < scales_target; ++scales_done) {
                const uint64_t packed = miss_scratch_[scales_done];
                const int32_t blk = (int32_t) (packed >> 32);
                if (!sorted) h_miss_slots_[scales_done] = (int32_t) (packed & 0xFFFFFFFFull);
                if (half_scale_elems_ > 0) {   // FP16 has no scale tables (and a null staging scale buffer)
                    std::memcpy(h_stage_scales_ + (size_t) scales_done * 2 * (size_t) half_scale_elems_,
                                L.h_k_scale.data() + (size_t) blk * (size_t) half_scale_elems_, (size_t) half_scale_bytes_);
                    std::memcpy(h_stage_scales_ + ((size_t) scales_done * 2 + 1) * (size_t) half_scale_elems_,
                                L.h_v_scale.data() + (size_t) blk * (size_t) half_scale_elems_, (size_t) half_scale_bytes_);
                }
            }
        }

        if (completed_runs == next_run && !read_ok) break;

        const int n = file_.wait(comps, 128, 5000);
        if (n < 0) {
            read_ok = false;
            if (first_err.empty()) first_err = "kv_disk: DirectFile::wait failed";
            break;
        }
        if (n == 0) {
            if (stop_requested_.load(std::memory_order_acquire)) {
                read_ok = false;
                if (first_err.empty()) first_err = "kv_disk: worker stopped during pending read";
                break;
            }
            continue;
        }
        for (int j = 0; j < n; ++j) {
            if (comps[j].tag == platform::DirectFile::WAKE_TAG) continue;
            const uint64_t r_idx = comps[j].tag;
            const uint32_t expect = (r_idx < (uint64_t) n_runs)
                                        ? (uint32_t) (run_scratch_[(size_t) r_idx] & 0xFFFFFFFFull) *
                                              (uint32_t) page_bytes_
                                        : 0u;
            if (!comps[j].ok || expect == 0 || comps[j].bytes != expect) {
                read_ok = false;
                if (first_err.empty()) {
                    first_err = "kv_disk: short or failed disk read (bytes=" + std::to_string(comps[j].bytes) +
                                ", " + platform::os_error_text(comps[j].os_error) + ")";
                }
            }
            ++completed_runs;
        }
    }

    if (!read_ok) {
        latch_error(first_err);
        return;
    }

    {
        std::lock_guard<std::mutex> lk(cnt_mu_);
        counters_.disk_reads += (uint64_t)(count-local);
        counters_.bytes_read += (uint64_t)(count-local) * page_bytes_;
        counters_.read_batches += 1;
    }
}

}  // namespace basalt::kernels
