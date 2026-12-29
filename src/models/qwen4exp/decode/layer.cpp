#include "ram_index.hpp"
#include "basalt/core/elastic_array.hpp"
#include <chrono>
#include <thread>
#include "basalt/core/on_device.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/models/qwen4exp/kernels/index_filter.hpp"
// src/models/qwen4exp/decode/layer.cpp - the QSA layer's state: KV layout and pools, prompt layout, cell copy, attention pools.
#include "basalt/core/device_copy.hpp"
#include "basalt/core/vmm.hpp"
#include <cstdlib>
#include "layer_internal.hpp"
#include "basalt/models/qwen4exp/decode/layer.hpp"
#include "basalt/models/qwen4exp/decode/native_head.hpp"
#include "basalt/models/qwen4exp/decode/kv_arena.hpp"
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/models/qwen4exp/kernels/gdn.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q4.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q8.hpp"
#include "basalt/models/qwen4exp/kernels/kv_disk.hpp"
#include "basalt/models/qwen4exp/kernels/kv_k8v5.hpp"
#include "basalt/kernels/quantize_act.hpp"
#include "basalt/models/qwen4exp/kernels/rope.hpp"
#include "basalt/models/qwen4exp/kernels/router_top10.hpp"
#include "basalt/models/qwen4exp/kernels/s2_gemv_q8.hpp"
#include "basalt/models/qwen4exp/kernels/s_gemv.hpp"
#include "basalt/models/qwen4exp/kernels/shared_expert.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/models/qwen4exp/kernels/native_moe.hpp"
#include "basalt/models/qwen4exp/kernels/native_gdn.hpp"
#include "basalt/models/qwen4exp/kernels/native_gdn_preprocess.hpp"
#include "basalt/models/qwen4exp/kernels/native_router.hpp"
#include "basalt/models/qwen4exp/kernels/native_qsa.hpp"
#include "basalt/models/qwen4exp/kernels/native_qsa_indexer.hpp"
#include "basalt/models/qwen4exp/kernels/mrope.hpp"
#include "basalt/models/qwen4exp/kernels/native_rope.hpp"
#include "basalt/models/qwen4exp/kernels/fused_gr.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_decode_attn.hpp"
#include "basalt/models/qwen4exp/kernels/fused_gdn.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_select.hpp"
#include <algorithm>
#include <cstdlib>
#include <exception>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <tuple>
#include <vector>
#include "basalt/log.hpp"
namespace basalt::kernels {
void mf_init_map(const KvStreamMap&,int,const void*);
void mf_destroy_map(const KvStreamMap&);
}
namespace basalt::core {
namespace { bool g_kv_int8 = false, g_kv_q4 = false, g_kv_fp4 = false, g_kv_hybrid = false, g_kv_k8v5 = false; }
void qsa_set_kv_int8(bool enabled) { g_kv_int8 = enabled; }
bool qsa_kv_int8() { return g_kv_int8; }
void qsa_set_kv_fp4(bool enabled) { g_kv_q4 = g_kv_fp4 = enabled; }
bool qsa_kv_fp4() { return g_kv_q4; }
void qsa_set_kv_hybrid(bool enabled) { g_kv_hybrid = enabled; }
bool qsa_kv_hybrid() { return g_kv_hybrid; }
void qsa_set_kv_k8v5(bool enabled) { g_kv_k8v5 = enabled; }
bool qsa_kv_k8v5() { return g_kv_k8v5; }
// ================================ the QSA mixer ================================
namespace {
// KV streaming: 0 keeps every cell in VRAM.
int64_t g_kv_resident = 0;
// The widest single-sequence window the run resolves KV for; main sized the streaming minimum for 8 (qsa_kv_resident_min).
int g_kv_window_rows = 8;
uint64_t g_kv_host_bytes = 0;
std::string g_kv_disk_dir;
// the elastic KV's floor (0: off)
int64_t g_kv_elastic = 0;
bool g_kv_lazy = false;
bool g_kv_external = false;   // the K/V pool arrays of a whole state are the caller's
QsaKvGroup* g_kv_group = nullptr;

/// How one state holds its K/V: `mode` as in QsaState::kv_mode, `slots` VRAM pages of `pages` logical ones.
struct KvPlan {
    int mode = 0;
    int64_t pages = 0, slots = 0, pooled_rows = 0;
};
KvPlan kv_plan(const QsaShapes& s, int64_t max_cells, int64_t ring_cells) {
    KvPlan p;
    p.pages = (max_cells + s.page_size - 1) / s.page_size;
    p.slots = p.pages;
    p.pooled_rows = max_cells / s.idx_block + 2;
    if (ring_cells < 0) return p;   // ring_cells < 0: always fully resident
    if (ring_cells > 0) {
        const int64_t r = (ring_cells + s.page_size - 1) / s.page_size;
        if (r < p.pages) { p.mode = 2; p.slots = r; p.pooled_rows = 2; }   // the drafter has no indexer
    } else if (g_kv_resident > 0) {
        const int64_t r = (std::max(g_kv_resident, qsa_kv_resident_min()) + s.page_size - 1) / s.page_size;
        if (r < p.pages) { p.mode = 1; p.slots = r; }
    }
    return p;
}
// Whole and streamed states can page pooled keys and RoPE. The drafter's ring stays fixed.
bool kv_elastic_layout(const QsaShapes& s, const KvPlan& p) {
    return (p.mode == 0 || p.mode == 1) && s.idx_block > 0 && s.page_size % s.idx_block == 0;
}
bool kv_elastic_state(const QsaShapes& s, const KvPlan& p) { return g_kv_elastic > 0 && kv_elastic_layout(s, p); }
/// An elastic state's K/V pool arrays, the row bytes of each a page, in the format its flags say.
std::vector<uint64_t> kv_page_bytes(const QsaShapes& s, const KvPlan& p, bool hybrid, bool k8v5, bool q4, bool int8) {
    if (p.mode != 0) return {};   // streamed K/V uses fixed slots outside the arena
    const uint64_t pr = (uint64_t) s.n_head_kv * s.page_size;
    const uint64_t code = pr * s.head_dim, scale = pr * (s.head_dim / basalt::kernels::KV_Q8_GROUP) * 2;
    const uint64_t q4_row = basalt::kernels::kv_q4_bytes_per_head((int) s.head_dim);
    if (hybrid) return {code, scale, pr * q4_row};
    if (k8v5) return {pr * basalt::kernels::kv_k8v5_key_bytes_per_head((int) s.head_dim), pr * basalt::kernels::kv_k8v5_value_bytes_per_head((int) s.head_dim)};
    if (q4) return {pr * q4_row, pr * q4_row};
    if (int8) return {code, code, scale, scale};
    return {code * 2, code * 2};
}
// A whole-in-VRAM state's page table is the identity (logical page p at p * page_mul) and nothing writes it: one table per
// (device, pages, multiplier) serves every such state of the process, so a session's layers and all its slots read one
// table and a long context does not cost a table per layer of every slot.  Null when the device has no memory for it.
int32_t* identity_page_table(int64_t pages, int64_t mul) {
    static std::mutex mu;
    static std::map<std::tuple<int, int64_t, int64_t>, int32_t*> tables;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return nullptr;
    const std::lock_guard<std::mutex> lock(mu);
    int32_t*& t = tables[{dev, pages, mul}];
    if (t != nullptr) return t;
    std::vector<int32_t> tab((size_t) pages);
    for (int64_t i = 0; i < pages; ++i) tab[(size_t) i] = (int32_t) (i * mul);
    if (cudaMalloc((void**) &t, std::max<size_t>(tab.size() * 4, 4)) != cudaSuccess) {
        (void) cudaGetLastError();
        t = nullptr;
        return nullptr;
    }
    basalt::core::device_copy(t, tab.data(), tab.size() * 4, cudaMemcpyHostToDevice);
    return t;
}
uint64_t kv_pool_bytes(const QsaShapes& s, int64_t pages, bool k8v5, bool hybrid, bool int8) {
    if (k8v5) {   // K8V5: the rotated Q8_0 K blocks plus the rotated Q5_1 V blocks (kv_k8v5.hpp)
        const uint64_t rows = (uint64_t) pages * s.page_size * s.n_head_kv;
        return rows * basalt::kernels::kv_k8v5_bytes_per_head((int) s.head_dim) + 64;
    }
    if (hybrid) {   // K8V4: the INT8 K half (codes + scales) plus the Q4_0 V half (kv_q4.hpp's rotation)
        const uint64_t rows = (uint64_t) pages * s.page_size * s.n_head_kv;
        return rows * (uint64_t) s.head_dim + rows * (uint64_t) (s.head_dim / basalt::kernels::KV_Q8_GROUP) * 2 +
               rows * basalt::kernels::kv_q4_bytes_per_head((int) s.head_dim) + 64;
    }
    if (g_kv_q4) return (uint64_t) pages * s.page_size * basalt::kernels::kv_q4_bytes_per_cell(s) + 64;
    return int8 ? (uint64_t) pages * s.page_size * basalt::kernels::kv_q8_bytes_per_cell(s) + 64
                : (uint64_t) pages * s.n_head_kv * s.page_size * s.head_dim * 2 * 2;
}
}  // namespace

void qsa_set_kv_resident(int64_t cells) { g_kv_resident = cells > 0 ? cells : 0; }
int64_t qsa_kv_resident() { return g_kv_resident; }
void qsa_set_kv_disk_dir(const std::string& dir) { g_kv_disk_dir = dir; }
const std::string& qsa_kv_disk_dir() { return g_kv_disk_dir; }
// The FP32 index has its own CUDA virtual mapping. It is independent of
// where the K/V bytes live. Limit the RAM experiment to the fixed, streamed
// NVFP4 profile used by the two-card 256K runs.
static bool stream_index_allowed(int64_t cells) {
    if (!g_kv_fp4 || !g_kv_q4 || g_kv_elastic > 0) return false;
    if (!g_kv_disk_dir.empty()) return true;
    return cells == 262144 && g_kv_resident > 0 &&
           std::max(g_kv_resident, qsa_kv_resident_min()) <= cells - 4;
}
uint64_t qsa_index_prefix(int64_t cells) {
    if (!stream_index_allowed(cells)) return 0;
    const char* s=std::getenv("BKV_INDEX_MIB");
    if (!s) return 0;
    char* end=nullptr;
    const long mib=std::strtol(s,&end,10);
    if (*end || mib<2 || mib>cells/8192-2 || (mib&1)) return 0;
    return uint64_t(mib)<<20;
}

// A zero prefix can also mean that the whole FP32 index lives in RAM.
bool qsa_index_tiered(int64_t cells) {
    const char* full = std::getenv("BKV_INDEX_HOST");
    return qsa_index_prefix(cells) || (full && !std::strcmp(full, "1") && stream_index_allowed(cells));
}
static int hint_bits() {
    const char* v=std::getenv("BKV_BITS");
    if (v && !std::strcmp(v,"7")) return 7;
    if (v && !std::strcmp(v,"6")) return 6;
    return v && !std::strcmp(v,"12") ? 12 : 8;
}
static int64_t hint_rows(int64_t rows, int dim, int64_t cells) {
    const char* mode=std::getenv("BKV_FILTER");
    const auto bytes=qsa_index_prefix(cells);
    return mode && *mode=='1' && dim==128 && qsa_index_tiered(cells) ? std::max<int64_t>(0,rows-2-int64_t(bytes/512)) : 0;
}
// Reuse the device VMM allocator for the TP2 pooled prefix and the packed
// selector workspace. The tail stays accessible from both ranks in host RAM.
static bool tp_elastic_index(int64_t cells) {
    const char* value=std::getenv("BKV_ELASTIC_INDEX");
    const char* slots=std::getenv("BKV_REQUIRED_SLOTS");
    return cells==262144 && value && !std::strcmp(value,"1") && slots && !std::strcmp(slots,"12")
        && qsa_index_prefix(cells)>0 && vmm::supported() && vmm::granularity()>0;
}
uint64_t tp_index_device_bytes(int64_t cells) {
    const auto prefix=qsa_index_prefix(cells);
    if (!tp_elastic_index(cells)) return prefix;
    const auto bytes=uint64_t(hint_rows(cells/4+2,128,cells))*16*hint_bits();
    const auto g=vmm::granularity();
    return prefix+((bytes+g-1)/g)*g;
}

struct DiskIndex {
    std::unique_ptr<ElasticArray> gpu;
    ElasticArray packed;
    uint64_t packed_bytes=0;
    uint64_t prefix_backed() const {return gpu ? gpu->backed() : prefix;}
    uint64_t mapped() const {return prefix_backed()+packed.backed();}
    uint64_t prefix_need(int64_t end) const {
        return std::min<uint64_t>(prefix,(uint64_t(std::clamp<int64_t>(end,0,262144)+259)/4+2)*512);
    }
    uint64_t packed_need(int64_t end) const {
        // The very same bytes can contain FP32 keys or BF16 prompt tiles
        // while those fit. Cover the widest representation of the prefix.
        const uint64_t bytes=(uint64_t(std::clamp<int64_t>(end,0,262144)+259)/4+2)*512;
        return bytes>prefix ? std::min(packed_bytes,bytes-prefix) : 0;
    }
    bool enough(int64_t end) const {
        return !gpu || (gpu->backed()>=prefix_need(end) && packed.backed()>=packed_need(end));
    }
    bool ensure(int64_t end,std::string& err) {
        if (!gpu) return true;
        if (!gpu->usable() || !packed.usable()) {err="uncertain TP2 index backing";return false;}
        return gpu->ensure(prefix_need(end),0,err) && (!packed_need(end) || packed.ensure(packed_need(end),0,err));
    }
    bool trim(uint64_t head,uint64_t words) {
        if (!gpu) return true;
        packed.trim(words); gpu->trim(head);
        return gpu->usable() && packed.usable();
    }
    basalt::kernels::IndexHint hint{};
    uint8_t* addr=nullptr;
    unsigned long long h_gpu=0,h_host=0,h_tail=0;
    uint64_t boundary=0;
    bool borrowed=false;
    uint64_t prefix=0,total=0;
    uint8_t* kv_host = nullptr;
    uint64_t kv_mapped = 0;
    // Reserve both planes for the lifetime of the captured graphs. Physical
    // host pages are committed in pairs as this sequence grows.
    static constexpr uint64_t stripe = 2ull << 20;
    static constexpr int per_plane = 18;
    static constexpr uint64_t plane = stripe * per_plane;
    unsigned long long backing[2][per_plane]{};
    int stripes = 0;
    bool elastic_host = false;

    uint8_t* part(int side, int i) const {
        return kv_host + side * plane + i * stripe;
    }
    bool set_stripes(int n) {
        if (n < 0 || n > per_plane) return false;
        while (stripes > n) {
            for (int k = 0; k < 2; ++k) {
                auto& h = backing[k][stripes-1];
                if (h && !vmm::unmap(part(k, stripes-1), stripe, h)) return false;
                h = 0;
            }
            --stripes;
        }
        while (stripes < n) {
            const int j = stripes;
            for (int k = 0; k < 2; ++k) {
                auto& h = backing[k][j];
                h = vmm::map_host(part(k,j), stripe);
                if (!h) {
                    if (k) {
                        if (!vmm::unmap(part(0,j), stripe, backing[0][j])) std::abort();
                        backing[0][j]=0;
                    }
                    return false;
                }
            }
            ++stripes;
        }
        return true;
    }
    bool reserve_kv() {
        const auto grain = vmm::host_granularity();
        if (!grain || stripe % grain) return false;
        elastic_host = true;
        kv_host = vmm::reserve(2 * plane, stripe);
        kv_mapped = 2 * plane;
        return kv_host && set_stripes(1);
    }
    void release_kv() {
        if (!kv_host) return;
        if (!elastic_host) { vmm::free_host(kv_host, kv_mapped); return; }
        for (int k=0; k<2; ++k)
            for (int i=0; i<per_plane; ++i)
                if (backing[k][i]) vmm::unmap(part(k,i), stripe, backing[k][i]);
        vmm::release_range(kv_host, 2 * plane);
    }
    bool open(uint64_t head,uint64_t size) {
        const uint64_t page=vmm::granularity(), host_page=vmm::host_granularity();
        if (!page || !host_page || head>=size || head%page || head%host_page) return false;
        prefix=head;
        const uint64_t grain=std::max(page,host_page);
        total=((size+grain-1)/grain)*grain;
        addr=vmm::reserve(total,grain);
        if (!addr) return false;
        if (prefix && tp_elastic_index(int64_t(size / 512 - 2) * 4)) {
            std::string err;
            gpu=std::make_unique<ElasticArray>();
            if (!gpu->open_at(addr,prefix,err,1) || !gpu->ensure(prefix_need(0),0,err)) return false;
        } else if (prefix) {
            h_gpu=vmm::map(addr,prefix);
            if (!h_gpu) return false;
        }
        // Separate independently mutable pages from the region which can
        // be deduplicated. The backing of the two spare rows is private.
        const int64_t cells = int64_t(size / 512 - 2) * 4;
        const auto limit = frozen_end(cells);
        const bool eligible = (cells == 262144 || cells == 524288 || cells == 1048576) &&
            size == uint64_t(cells / 4 + 2) * 512 && prefix < limit && !(limit % grain);
        boundary = eligible ? limit : total;
        h_host = vmm::map_host(addr + prefix, boundary - prefix);
        if (!h_host) return false;
        if (boundary < total) h_tail = vmm::map_host(addr + boundary, total - boundary);
        return boundary == total || h_tail;
    }
    ~DiskIndex() {
        release_kv();
        if (!addr) return;
        if (h_tail) vmm::unmap(addr + boundary, total - boundary, h_tail);
        if (borrowed) vmm::unmap_only(addr + prefix, boundary - prefix);
        if (h_host) vmm::unmap(addr + prefix, boundary - prefix, h_host);
        gpu.reset();
        if (h_gpu) vmm::unmap(addr,prefix,h_gpu);
        vmm::release_range(addr,total);
    }
};
// One request, two ranks. The geometry is shared by all QSA layers of a slot.
// Map no new bytes between graph launches when the previous extent already fits.
bool tp_index_resize(SessionState& a, SessionState& b, int slot, int64_t end, bool retire, std::string& err) {
    if (!a.qsa_states || !a.qsa_alloc || a.max_cells!=262144) return true;
    if (!kernels::KvDiskBacking::resize_prefix_pair(a.kv_disk, b.kv_disk, end, retire, err)) return false;
    const auto* first=a.qsa_states[a.qsa_ord0].disk_index;
    if (!first || !first->gpu) return true;
    if (!first->gpu->usable() || !first->packed.usable()) {err="invalid TP2 mapping";return false;}
    if (!retire && first->enough(end)) return true;
    if (a.qsa_alloc!=10 || b.qsa_alloc!=10 || !b.qsa_states) {err="unexpected TP2 index layers";return false;}
    DiskIndex* indices[20];
    int count=0;
    const auto prior=first->mapped();
    for (auto* u : {&a,&b}) for (int j=0;j<10;++j) {
        auto* idx=u->qsa_states[u->qsa_ord0+j].disk_index;
        if (!idx || !idx->gpu || idx->mapped()!=prior || !idx->gpu->usable() || !idx->packed.usable()) {
            err="inconsistent TP2 index backing";
            return false;
        }
        indices[count++]=idx;
    }
    const auto head=first->prefix_backed(), words=first->packed.backed();
    if (retire) {
        for (auto* idx:indices) {
            if (!idx->trim(idx->prefix_need(end),idx->packed_need(end))) {err="TP2 index unmap failed";return false;}
        }
    } else {
        for (auto* idx:indices) {
            if (!idx->ensure(end,err)) {
                for (auto* undo:indices)
                    if (!undo->trim(head,words)) err="TP2 index mapping rollback failed";
                return false;
            }
        }
    }
    const auto now=first->mapped();
    if (now!=prior)
        basalt::log::info("basalt", "TP_INDEX_VMM slot=%d end=%lld retire=%d before=%llu after=%llu",
            slot,(long long)end,int(retire),(unsigned long long)(20*prior),(unsigned long long)(20*now));
    return true;
}
bool ram_resize_enabled() {
    static const bool enabled=[] {
        const char* v=std::getenv("BKV_RAM_GROW");
        const char* n=std::getenv("BKV_REQUIRED_SLOTS");
        const char* g=std::getenv("BKV_GROUP");
        return v && !std::strcmp(v, "1") && n && !std::strcmp(n, "12") && g && !std::strcmp(g, "1");
    }();
    return enabled;
}

int ram_stripes_for(int64_t end) {
    // Leave space for speculative rows and the last partial four-cell page.
    const uint64_t cells = end >= 262144-256 ? 262144 : uint64_t(std::max<int64_t>(0,end))+256;
    return int((cells * 144 + DiskIndex::stripe-1) / DiskIndex::stripe);
}

int ram_stripes(const SessionState& u) {
    if (u.max_cells!=262144 || u.kv_disk || u.qsa_ord0 || u.qsa_alloc!=10 || !u.qsa_states) return 0;
    const auto* m=u.qsa_states[0].disk_index;
    return m && m->elastic_host ? m->stripes : 0;
}

// Re-check immediately before pinning. System swap is global: never change
// swappiness or try to evict unrelated applications. Sample only near pressure.
bool ram_admit(uint64_t bytes,int slot) {
    const uint64_t floor=bytes+(4096ull<<20);
    auto avail=platform::available_memory();
    if (avail>=floor+(3072ull<<20)) return true;
    platform::release_free_heap();
    uint64_t prev=0;
    int stable=0;
    for (int i=0; i<=100; ++i) {
        if (i) std::this_thread::sleep_for(std::chrono::milliseconds(200));
        avail=platform::available_memory();
        unsigned long long pages=0;
        if (auto* f=std::fopen("/proc/vmstat","r")) {
            char line[256];
            while (std::fgets(line,sizeof(line),f))
                if (std::sscanf(line,"pswpout %llu",&pages)==1) break;
            std::fclose(f);
        }
        stable=(avail>=floor && (!i || pages==prev)) ? stable+1 : 0;
        prev=pages;
        if (stable>=3) return true;
        if (i==2 || i==100) basalt::log::info("basalt","RAM_WAIT slot=%d available_mib=%llu need_mib=%llu ms=%d",
            slot,(unsigned long long)(avail>>20),(unsigned long long)(floor>>20),200*i);
    }
    return false;
}

// Called with the cards idle. The caller will not launch a window after
// a failed operation. Neither a popped segment nor a new one holds a live row.
bool ram_resize(SessionState& a, SessionState& b, int dev, int slot, int desired, std::string& err) {
    const int old=ram_stripes(a);
    if (!old || old!=ram_stripes(b) || desired<1 || desired>DiskIndex::per_plane) {
        err="invalid NVFP4 backing geometry";
        return false;
    }
    for (auto* u : {&a, &b}) for (int j=0; j<10; ++j) {
        const auto& s=u->qsa_states[j];
        const auto* m=s.disk_index;
        if (!m || !m->elastic_host || !s.kv_fp4 || m->stripes!=old ||
            s.host.k_q4!=m->kv_host || s.host.v_q4!=m->kv_host+DiskIndex::plane) {
            err="inconsistent NVFP4 host mapping";
            return false;
        }
    }
    constexpr uint64_t step=40*DiskIndex::stripe;
    if (desired>old && !ram_admit(step*(desired-old),slot)) {
        err="insufficient RAM for next NVFP4 range";
        return false;
    }
    auto adjust=[&](int target) {
        for (int rank : {0,dev}) {
            const OnDevice on(rank);
            if (!on.ok()) return false;
            for (int j=0; j<10; ++j) {
                auto& m=*(rank ? b : a).qsa_states[j].disk_index;
                if (!m.set_stripes(target)) return false;
            }
        }
        return true;
    };
    if (!adjust(desired)) {
        // New stripes are still empty. On shrink, the suffix has already
        // been discarded. Never proceed with inconsistent device mappings.
        if (desired<old || !adjust(old)) {
            basalt::log::info("basalt","fatal: cannot restore NVFP4 mappings");
            std::abort();
        }
        err="could not extend pinned NVFP4 pages";
        return false;
    }
    basalt::log::info("basalt","RAM_RANGE slot=%d old=%d new=%d mib=%d",slot,old,desired,desired*80);
    return true;
}

uint64_t ram_pair_bytes(int64_t cells, int slots, int64_t prompt_cache, int64_t chunk) {
    const char* group = std::getenv("BKV_GROUP");
    const auto prefix = qsa_index_prefix(cells);
    const bool supported = g_kv_disk_dir.empty() ? cells == 262144 : (cells == 524288 || cells == 1048576);
    if (!supported || !qsa_index_tiered(cells) || prompt_cache || slots < 2 || chunk != 2048 ||
        !group || std::strcmp(group, "1") || prefix >= frozen_end(cells)) return 0;
    return frozen_end(cells) - prefix;
}

bool ram_index_shared(const SessionState& s) {
    if (!s.qsa_states) return false;
    for (int64_t j = 0; j < s.qsa_alloc; ++j) {
        const auto* p = s.qsa_states[s.qsa_ord0 + j].disk_index;
        if (p && p->borrowed) return true;
    }
    return false;
}

// Both cards are idle. Confirm the exact bytes before mapping either rank
// read-only. The device pointer captured by the graphs never changes. No
// K/V pools, scales, unfinished blocks or inter-request data are shared.
bool ram_index_join(SessionState& a, SessionState& b, int peer, int slot, bool idle, std::string& err) {
    if ((a.max_cells != 262144 && a.max_cells != 524288 && a.max_cells != 1048576) ||
        b.max_cells != a.max_cells || bool(a.kv_disk) != bool(b.kv_disk) ||
        !a.qsa_states || !b.qsa_states || a.qsa_alloc != 10 || a.qsa_alloc != b.qsa_alloc ||
        peer <= 0 || a.qsa_ord0 || b.qsa_ord0) {
        err = "invalid TP2 RAM index pair";
        return false;
    }
    uint64_t bytes = 0;
    for (int j = 0; j < 10; ++j) {
        auto& l = a.qsa_states[j];
        auto& r = b.qsa_states[j];
        auto* x = l.disk_index;
        auto* y = r.disk_index;
        if (!x || !y || x->boundary != frozen_end(a.max_cells) || y->boundary != x->boundary ||
            x->prefix != y->prefix || x->prefix >= x->boundary ||
            !x->h_host || y->borrowed || !y->h_host || l.idx_pooled_stride != 128 || r.idx_pooled_stride != 128) {
            err = "incompatible TP2 RAM index mapping";
            return false;
        }
        const uint64_t span = x->boundary - x->prefix;
        if (std::memcmp(x->addr + x->prefix, y->addr + y->prefix, span)) {
            // Unmatched prompt data stays private. A difference in the
            // initial zeroes would invalidate the admission budget.
            if (idle) {
                err = "TP2 idle index is not identical";
                return false;
            }
            basalt::log::info("basalt", "RAM_INDEX_PRIVATE slot=%d first_difference=%d", slot, j);
            return true;
        }
        bytes += span;
    }
    // Fail closed on a mapping error. A failed substitution still has the
    // original handle until the alias has been installed successfully.
    for (int j = 0; j < 10; ++j) {
        auto& x = *a.qsa_states[j].disk_index;
        auto& y = *b.qsa_states[j].disk_index;
        const uint64_t span = x.boundary - x.prefix;
        {
            const OnDevice on(0);
            if (!on.ok()) { err = "cannot select GPU for TP2 index mapping"; return false; }
            if (!vmm::set_access(x.addr + x.prefix, span, true)) {
                err = "cannot protect the owner of the TP2 index";
                return false;
            }
        }
        const OnDevice on(peer);
        if (!on.ok()) { err = "cannot select GPU for TP2 index mapping"; return false; }
        auto* dest = y.addr + y.prefix;
        if (!vmm::unmap_only(dest, span)) {
            err = "cannot detach the duplicate TP2 index";
            return false;
        }
        if (!vmm::map_handle(dest, span, x.h_host, true)) {
            if (!vmm::map_handle(dest, span, y.h_host)) {
                vmm::release(y.h_host);
                y.h_host = 0;
            }
            err = "cannot attach the read-only TP2 index";
            return false;
        }
        const auto previous = y.h_host;
        y.h_host = 0;
        y.borrowed = true;
        if (!vmm::release(previous)) {
            err = "cannot release the duplicate TP2 index";
            return false;
        }
    }
    basalt::log::info("basalt", "RAM_INDEX_JOIN slot=%d idle=%d layers=10 bytes=%llu readonly=1",
                      slot, int(idle), (unsigned long long)bytes);
    return true;
}

// Rebind the second GPU before writing a new sequence. A branch can keep
// existing rows, while a new prompt immediately zeroes both private copies.
bool ram_index_split(SessionState& a, SessionState& b, int peer, int slot, bool retain, std::string& err) {
    if (!ram_index_shared(b)) return true;
    if (!a.qsa_states || a.qsa_alloc != 10 || b.qsa_alloc != 10 || a.qsa_ord0 || b.qsa_ord0) {
        err = "invalid shared index at reuse";
        return false;
    }
    uint64_t bytes = 0;
    for (int j = 0; j < 10; ++j) {
        const auto* y = b.qsa_states[j].disk_index;
        if (y && y->borrowed) bytes += y->boundary - y->prefix;
    }
    auto available = basalt::platform::available_memory();
    if (a.max_cells == 1048576 && a.kv_disk && b.kv_disk && available &&
        available < bytes + (5376ull << 20)) {
        // A burst of short or different prompts needs private indices.
        // Reclaim the rotating copies before the next allocation.
        for (int step=0; step<2; ++step) {
            for (int rank : {0,peer}) {
                const OnDevice on(rank);
                if (!on.ok()) {err="cannot select device for prompt release";return false;}
                if (!(rank ? b : a).kv_disk->trim_prompt(err)) return false;
            }
            available = basalt::platform::available_memory();
            if (available>=bytes+(4352ull<<20)) break;
        }
    }
    if (ram_resize_enabled() && !ram_admit(bytes,slot)) {
        err="insufficient RAM to split the shared TP2 index";
        return false;
    }
    if (!available || (!ram_resize_enabled() && available < bytes + (3500ull << 20))) {
        err = "insufficient free RAM to privatize the TP2 index";
        return false;
    }
    for (int j = 0; j < 10; ++j) {
        auto* yp = b.qsa_states[j].disk_index;
        if (!yp || !yp->borrowed) continue;
        auto& x = *a.qsa_states[j].disk_index;
        auto& y = *yp;
        const auto span = y.boundary - y.prefix;
        auto* dest = y.addr + y.prefix;
        {
            const OnDevice on(peer);
            if (!on.ok()) { err = "cannot select GPU for TP2 index mapping"; return false; }
            if (!vmm::unmap_only(dest, span)) {
                err = "cannot detach the read-only index";
                return false;
            }
            y.borrowed = false;
            y.h_host = vmm::map_host(dest, span);
            if (!y.h_host) {
                y.borrowed = vmm::map_handle(dest, span, x.h_host, true);
                err = "cannot restore a private index";
                return false;
            }
            if (retain) std::memcpy(dest, x.addr + x.prefix, span);
        }
        const OnDevice on(0);
        if (!on.ok()) { err = "cannot select GPU for TP2 index mapping"; return false; }
        if (!vmm::set_access(x.addr + x.prefix, span, false)) {
            err = "cannot restore index owner writes";
            return false;
        }
    }
    basalt::log::info("basalt", "RAM_INDEX_SPLIT slot=%d retain=%d bytes=%llu",
                      slot, int(retain), (unsigned long long)bytes);
    return true;
}

// main sized the streamed minimum for 8-row windows; the start sets the run's own width with the KV flags.
void qsa_set_kv_window_rows(int rows) { g_kv_window_rows = rows > 0 ? rows : 8; }
int qsa_kv_window_rows() { return g_kv_window_rows; }
int64_t qsa_kv_resident_min_for_rows(int rows) {
    // every block a window's resolves can name, as cells (kv_stream.hpp); main's 20,480 stays the floor, so a
    // width-8 run sizes exactly as it did before the window widened.
    const QsaShapes s = basalt::kernels::qsa_real_shapes();
    const int64_t need = basalt::kernels::kv_stream_window_blocks(s, rows) * s.page_size;
    return need > 20480 ? need : 20480;
}
int64_t qsa_kv_resident_min() { return qsa_kv_resident_min_for_rows(g_kv_window_rows); }
uint64_t qsa_kv_host_bytes() { return g_kv_host_bytes; }

uint64_t qsa_kv_floor_bytes(const ModelGeometry& g, int64_t max_cells, int64_t states, bool owns_rope, uint64_t gran, int64_t cells,
                            bool draft, int64_t ring_cells) {
    const QsaShapes s = qsa_shapes(g);
    const KvPlan p = kv_plan(s, max_cells, ring_cells);
    if (states <= 0 || !kv_elastic_layout(s, p)) return 0;
    // the format as qsa_state_init sets it: the main layers' (ring_cells 0), or the drafter's (MtpDrafter::load: INT8 for
    // K8V4 and K8V5, never grouped)
    const bool hybrid = !draft && g_kv_hybrid, k8v5 = !draft && !hybrid && g_kv_k8v5, q4 = !hybrid && !k8v5 && g_kv_q4,
               int8 = !hybrid && !k8v5 && !g_kv_q4 && (g_kv_int8 || (draft && (g_kv_hybrid || g_kv_k8v5)));
    const std::vector<uint64_t> kv = kv_page_bytes(s, p, hybrid, k8v5, q4, int8);
    const auto arr = [&](uint64_t pb, uint64_t tail) { return KvArena::array_bytes(pb, tail, p.pages, s.page_size, 0, gran, cells); };
    // the pool arrays share one range when every size of page has the same count (the session's QsaKvGroup)
    std::vector<uint64_t> sizes;
    std::vector<int64_t> per;
    for (uint64_t b : kv) {
        size_t i = 0;
        while (i < sizes.size() && sizes[i] != b) ++i;
        if (i == sizes.size()) { sizes.push_back(b); per.push_back(0); }
        ++per[i];
    }
    bool grouped = !draft && !kv.empty();
    for (int64_t n : per) grouped = grouped && n == per[0];
    const uint64_t row = (uint64_t) s.idx_dim * 4, rope_row = (uint64_t) (s.n_rot / 2) * 4;
    const bool pooled_grouped = grouped && s.page_size == s.idx_block;
    uint64_t b = 0;
    if (grouped) {
        for (uint64_t sz : sizes) b += arr(sz * (uint64_t) (states * per[0]), 0);
        if (pooled_grouped) b += arr(row * (uint64_t) states, 2 * row * (uint64_t) states);
    } else {
        for (uint64_t pb : kv) b += (uint64_t) states * arr(pb, 0);
    }
    if (!pooled_grouped) b += (uint64_t) states * arr((uint64_t) (s.page_size / s.idx_block) * row, 2 * row);
    if (owns_rope) b += 2 * arr((uint64_t) s.page_size * rope_row, 0);
    return b;
}

basalt::kernels::IndexHint index_hint(const DiskIndex* index) {
    return index ? index->hint : basalt::kernels::IndexHint{};
}

uint64_t qsa_state_host_bytes(const ModelGeometry& g, int64_t max_cells, int64_t ring_cells) {
    const QsaShapes s = qsa_shapes(g);
    const KvPlan p = kv_plan(s, max_cells, ring_cells);
    if (p.mode == 0) return 0;
    // the state's format as qsa_state_init sets it (a hybrid K8V4 state never streams)
    const int fmt = g_kv_k8v5 ? basalt::kernels::kKvK8V5
                  : g_kv_q4   ? basalt::kernels::kKvQ4
                  : g_kv_int8 ? basalt::kernels::kKvInt8
                              : basalt::kernels::kKvF16;
    if (!g_kv_disk_dir.empty() && p.mode == 1 && ring_cells == 0) {
        // Per-layer page-locked circular host ring allocated by qsa_state_init. The shared KvDiskBacking buffers
        // (pinned staging, pageable scale tables and I/O buffers, VRAM index scratch) are added once in memory_plan.
        return (uint64_t) basalt::kernels::kKvDiskDefaultRingBlocks *
                   basalt::kernels::kv_block_bytes(s, fmt) +
               4 * 256;
    }
    return (uint64_t) p.pages * basalt::kernels::kv_block_bytes(s, fmt) + 4 * 256;
}

uint64_t qsa_state_bytes(const ModelGeometry& g, int64_t max_cells, bool with_rope, int64_t ring_cells) {
    return qsa_state_bytes(g, max_cells, with_rope, ring_cells, g_kv_elastic > 0);
}

uint64_t qsa_state_bytes(const ModelGeometry& g, int64_t max_cells, bool with_rope, int64_t ring_cells, bool elastic_kv) {
    const QsaShapes s = qsa_shapes(g);
    const KvPlan p = kv_plan(s, max_cells, ring_cells);
    uint64_t n = 0;
    const bool elastic = elastic_kv && kv_elastic_layout(s, p);   // elastic: pooled keys & rope (and mode 0 K/V pools) live in arenas
    const bool elastic_pools = elastic && p.mode == 0;
    if (!elastic_pools && !(g_kv_external && p.mode == 0))
        n += kv_pool_bytes(s, p.slots, g_kv_k8v5 && ring_cells <= 0, g_kv_hybrid && ring_cells <= 0,
                           g_kv_int8 || g_kv_hybrid) + 4 * 16;   // K/V pools (the VRAM slots)
    if (p.mode != 0) n += (uint64_t) p.pages * 4;                              // page_table (whole: the shared identity)
    if (p.mode == 1) n += basalt::kernels::kv_stream_map_bytes(p.slots) + 6 * 16;   // the residency map
    n += (uint64_t) (s.idx_block - 1) * s.idx_dim * 4;                         // tail
    n += (uint64_t) s.idx_dim * 4;                                             // dead
    const bool tiered = !elastic && p.mode == 1 && !ring_cells && qsa_index_tiered(max_cells);
    if (tiered) n+=hint_rows(p.pooled_rows,s.idx_dim,max_cells)*(tp_elastic_index(max_cells) ? 8 : (16*hint_bits()+8))+32;
    if (!elastic && !tiered) n += (uint64_t) p.pooled_rows * s.idx_dim * 4;               // pooled
    n += 16;                                                                   // block_pos
    // The fixed NVFP4 streaming profile uses native_rope.cu, whose rope_table_for()
    // returns an empty table. Both the prompt and verify kernels compute angles.
    const bool native_rope = tiered || (p.mode == 1 && ring_cells == 0 && g_kv_fp4 && !g_kv_disk_dir.empty());
    if (with_rope && !elastic && !native_rope) n += (uint64_t) max_cells * (s.n_rot / 2) * 4 * 2;   // cos + sin tables
    n += basalt::kernels::qsa_step_bytes();                                    // counts
    n += (uint64_t) s.n_head * 4;                                              // pos_dev
    return align_up16(n) + 256;
}

uint64_t qsa_state_init(const ModelGeometry& g, int64_t max_cells, void* base, QsaState& st,
                        const QsaState* share_rope, int64_t ring_cells,
                        basalt::kernels::KvDiskBacking* kv_disk, int kv_disk_layer) {
    const QsaShapes s = qsa_shapes(g);
    const KvPlan p = kv_plan(s, max_cells, ring_cells);
    const int64_t pages = p.pages;
    Cursor c{(uint8_t*) base};
    st.kv_int8 = g_kv_int8 && !g_kv_q4;
    st.kv_q4 = g_kv_q4;
    st.kv_fp4 = g_kv_q4 && g_kv_fp4;
    // Hybrid K8V4, main layers only (the drafter's state is created with the globals toggled to INT8 -
    // core/mtp/load.cpp). Streamed mode is refused outright; program/cli/options.cpp validates it too, this is the backstop.
    if (g_kv_hybrid && ring_cells <= 0) {
        if (p.mode == 1) {
            basalt::log::error("basalt", "hybrid K8V4 KV does not support --kv-resident streaming");
            return 0;
        }
        st.kv_hybrid = true;
        st.kv_int8 = false;
        st.kv_q4 = false;
    }
    // K8V5, main layers only (the drafter's state is created with the global off and INT8 on - mtp/load.cpp).
    if (g_kv_k8v5) {
        if (ring_cells > 0) {
            basalt::log::error("basalt", "K8V5 KV does not support a KV ring");
            return 0;
        }
        st.kv_k8v5 = true;
        st.kv_int8 = false;
        st.kv_q4 = false;
    }
    st.kv_rot = st.kv_q4 || st.kv_k8v5;   // K8V4 rotates only V (below); K8V5 rotates K, V and Q
    st.kv_mode = p.mode;
    st.n_slots = p.slots;
    // Each slot owns an independent cross-layer pool. Only the first slot owns RoPE.
    // Only the fixed stream payload is repacked. Elastic indexer/RoPE arenas are independent.
    const int64_t pool_layers = g.n_qsa_layers();
    if (kv_disk != nullptr && st.kv_fp4) {
        if (base == nullptr || !g_kv_group || g_kv_group->layers != pool_layers || pool_layers != 10 ||
            kv_disk_layer < 0 || kv_disk_layer >= pool_layers || (kv_disk_layer > 0 && !share_rope) ||
            p.mode != 1 || ring_cells != 0 || g_kv_external || g_kv_lazy || g_kv_window_rows < 1 || g_kv_window_rows > 16 ||
            !st.kv_fp4 || !st.kv_rot || st.kv_hybrid || s.n_head != 8 || s.n_head_kv != 1 ||
            s.head_dim != 256 || s.page_size != 4 || (max_cells != 1048576 && max_cells != 524288 && max_cells != 262144) || (p.slots < 5120 || p.slots >= pages || p.slots%1024) ||
            kv_disk->max_blocks() != pages) {
            basalt::log::error("basalt", "MFlashKV shared pool requires TP2 8Q/1KV, 10 QSA layers, "
                               "262144, 524288 or 1048576 context, a multiple of 4096 resident cells and at most 16 verify rows");
            return 0;
        }
        if (kv_disk_layer > 0) {
            const uint64_t offset = qsa_state_bytes(g, max_cells, share_rope->owns_rope, 0) +
                                    (uint64_t) (kv_disk_layer - 1) * qsa_state_bytes(g, max_cells, false, 0);
            if (share_rope->kv_disk != kv_disk || share_rope->kv_disk_layer != 0 ||
                share_rope->n_slots != p.slots || share_rope->n_pages != pages ||
                !share_rope->k_q4 || !share_rope->v_q4 ||
                share_rope->k_q4 + offset != base) {
                basalt::log::error("basalt", "MFlashKV shared pool requires contiguous session layers");
                return 0;
            }
        }
    }
    const uint64_t rows = (uint64_t) p.slots * s.n_head_kv * s.page_size;   // VRAM rows: the slots
    const uint64_t q4_row = basalt::kernels::kv_q4_bytes_per_head((int) s.head_dim);
    const uint64_t k80_row = basalt::kernels::kv_k8v5_key_bytes_per_head((int) s.head_dim);
    const uint64_t q51_row = basalt::kernels::kv_k8v5_value_bytes_per_head((int) s.head_dim);
    st.kv_arena = nullptr;
    std::vector<uint8_t> rope_cos_host, rope_sin_host;   // the rope table, kept to fill the arena as it grows
    const bool elastic = kv_elastic_state(s, p);
    if (elastic) {
        // the same arrays, each in its own reserved range: per page, the row bytes of each array
        std::vector<uint64_t> page_bytes = kv_page_bytes(s, p, st.kv_hybrid, st.kv_k8v5, st.kv_q4, st.kv_int8);
        const size_t n_kv = page_bytes.size();
        const std::vector<uint64_t> kv_pb = page_bytes;
        // the pool arrays of a session's states share one range when they interleave evenly: every size of page takes the
        // same number of tenants (the page table's multiplier), array i of the state tenant t of its size's group
        std::string err;
        std::vector<int> tenant(n_kv, -1);   // the array's group (index into group->page_bytes), when grouped
        std::vector<int64_t> tenant_at(n_kv, 0);
        QsaKvGroup* grp = kv_pb.empty() ? nullptr : g_kv_group;
        if (grp != nullptr && !grp->refused && grp->layers > 0 && ring_cells <= 0) {
            if (grp->arena == nullptr) {
                std::vector<uint64_t> sizes;
                std::vector<int64_t> per;
                for (uint64_t b : kv_pb) {
                    size_t gi = 0;
                    while (gi < sizes.size() && sizes[gi] != b) ++gi;
                    if (gi == sizes.size()) { sizes.push_back(b); per.push_back(0); }
                    ++per[gi];
                }
                bool even = true;
                for (int64_t n : per) even = even && n == per[0];
                if (!even) grp->refused = true;
                else {
                    std::vector<uint64_t> stride;
                    for (uint64_t b : sizes) stride.push_back(b * (uint64_t) (grp->layers * per[0]));
                    std::vector<uint64_t> tails(stride.size(), 0);
                    // the layers' pooled indexer keys, a row of each layer every page (two spare rows of each past the last)
                    const bool pooled_rows = s.page_size == s.idx_block;
                    if (pooled_rows) {
                        const uint64_t prow = (uint64_t) s.idx_dim * 4 * (uint64_t) grp->layers;
                        stride.push_back(prow);
                        tails.push_back(2 * prow);
                    }
                    KvArena* ga = new KvArena();
                    if (!ga->open(stride, pages, s.page_size, err, tails)) {
                        basalt::log::error("basalt", "elastic KV: %s", err.c_str());
                        delete ga;
                        return 0;
                    }
                    ga->set_extent_cells(g_kv_elastic);
                    grp->arena = ga;
                    grp->mul = grp->layers * per[0];
                    grp->page_bytes = sizes;
                    grp->taken.assign(sizes.size(), 0);
                    grp->pooled = pooled_rows ? (int) sizes.size() : -1;
                    grp->pooled_taken = 0;
                }
            }
            if (!grp->refused) {
                std::vector<int64_t> now = grp->taken;
                bool fits = true;
                for (size_t i = 0; i < n_kv; ++i) {
                    size_t gi = 0;
                    while (gi < grp->page_bytes.size() && grp->page_bytes[gi] != kv_pb[i]) ++gi;
                    if (gi == grp->page_bytes.size() || now[gi] >= grp->mul) { fits = false; break; }
                    tenant[i] = (int) gi;
                    tenant_at[i] = now[gi]++;
                }
                if (!fits) {
                    basalt::log::error("basalt", "elastic KV: a state's pool arrays do not fit the session's shared range");
                    return 0;
                }
                grp->taken = now;
            }
        }
        const bool grouped = grp != nullptr && !grp->refused && grp->arena != nullptr && tenant[0] >= 0;
        // the indexer's pooled keys (one row per idx_block cells, two spare rows past the last block): a tenant of the
        // group's interleaved range, or this state's own; then, for the state that owns the rope table, its cos and sin rows
        const uint64_t row = (uint64_t) s.idx_dim * 4, rope_row = (uint64_t) (s.n_rot / 2) * 4;
        const bool pooled_grouped = grouped && grp->pooled >= 0;
        if (pooled_grouped && grp->pooled_taken >= grp->layers) {
            basalt::log::error("basalt", "elastic KV: a state's pooled keys do not fit the session's shared range");
            return 0;
        }
        const int64_t pooled_tenant = pooled_grouped ? grp->pooled_taken++ : -1;
        if (grouped) page_bytes.clear();   // the pool arrays are the group's; this state's own ranges are the rest
        const size_t n_own = grouped ? 0 : n_kv;
        std::vector<uint64_t> tails(page_bytes.size(), 0);
        if (!pooled_grouped) {
            page_bytes.push_back((uint64_t) (s.page_size / s.idx_block) * row);
            tails.push_back(2 * row);
        }
        const size_t rope_at = page_bytes.size();   // the cos array (sin follows), when this state owns the table
        if (share_rope == nullptr) {
            page_bytes.push_back((uint64_t) s.page_size * rope_row);
            page_bytes.push_back((uint64_t) s.page_size * rope_row);
            tails.resize(page_bytes.size(), 0);
        }
        // the table is built on the host (as below) and kept by the arena, which fills each page it maps from it
        if (share_rope == nullptr) {
            rope_cos_host.resize((size_t) max_cells * rope_row);
            rope_sin_host.resize((size_t) max_cells * rope_row);
            basalt::kernels::build_rope_table((int) s.n_rot, basalt::kernels::rope_scaling(), (int) max_cells,
                                              (float*) rope_cos_host.data(), (float*) rope_sin_host.data());
        }
        // a state whose arrays are all the group's has no range of its own
        KvArena* a = page_bytes.empty() ? nullptr : new KvArena();
        if (a != nullptr && !a->open(page_bytes, pages, s.page_size, err, tails)) {
            basalt::log::error("basalt", "elastic KV: %s", err.c_str());
            delete a;
            return 0;
        }
        if (share_rope == nullptr) {
            a->set_contents(rope_at, std::move(rope_cos_host));
            a->set_contents(rope_at + 1, std::move(rope_sin_host));
        }
        // mapped on the floor's grid: a deep request's pages go back to a shallower one, or to a streamed slot pool
        if (a != nullptr) a->set_extent_cells(g_kv_elastic);
        if (a != nullptr && !g_kv_lazy && !a->map(std::min(g_kv_elastic, max_cells), err)) {
            basalt::log::error("basalt", "elastic KV: %s", err.c_str());
            delete a;
            return 0;
        }
        if (grouped) {
            st.kv_group = grp->arena;
            st.page_mul = grp->mul;
            if (!g_kv_lazy && !grp->arena->map(std::min(g_kv_elastic, max_cells), err)) {
                basalt::log::error("basalt", "elastic KV: %s", err.c_str());
                delete a;
                return 0;
            }
        }
        st.kv_arena = a;
        if (pooled_grouped) {
            st.idx_pooled = (float*) (grp->arena->array((size_t) grp->pooled) + (uint64_t) pooled_tenant * row);
            st.idx_pooled_stride = s.idx_dim * grp->layers;
            st.idx_pooled_arena = grp->arena;
        } else {
            st.idx_pooled = (float*) a->array(n_own);
            st.idx_pooled_stride = s.idx_dim;
            st.idx_pooled_arena = a;
        }
        if (share_rope == nullptr) {
            st.cos_tab = (float*) a->array(rope_at);
            st.sin_tab = (float*) a->array(rope_at + 1);
        }
        if (!kv_pb.empty()) {
            // array i of the pool arrays: this state's own range, or its tenant of the group's
            const auto pool_array = [&](size_t i) -> uint8_t* {
                return grouped ? grp->arena->array((size_t) tenant[i]) + (uint64_t) tenant_at[i] * kv_pb[i] : a->array(i);
            };
            if (st.kv_hybrid) {
                st.k_q = (int8_t*) pool_array(0); st.k_scale = (uint16_t*) pool_array(1); st.v_q4 = pool_array(2);
            } else if (st.kv_k8v5) {
                st.k_q80 = pool_array(0); st.v_q51 = pool_array(1);
            } else if (st.kv_q4) {
                st.k_q4 = pool_array(0); st.v_q4 = pool_array(1);
            } else if (st.kv_int8) {
                st.k_q = (int8_t*) pool_array(0); st.v_q = (int8_t*) pool_array(1);
                st.k_scale = (uint16_t*) pool_array(2); st.v_scale = (uint16_t*) pool_array(3);
            } else {
                st.k_pool = (uint16_t*) pool_array(0); st.v_pool = (uint16_t*) pool_array(1);
            }
        }
    }
    if (!elastic || p.mode != 0) {
        if (g_kv_external && p.mode == 0) {
            // the caller's pools: the pointers stay null until it sets them
        } else if (st.kv_hybrid) {
            st.k_q = c.take<int8_t>(rows * s.head_dim);
            st.k_scale = c.take<uint16_t>(rows * (s.head_dim / basalt::kernels::KV_Q8_GROUP));
            st.v_q4 = c.take<uint8_t>(rows * q4_row);
        } else if (st.kv_k8v5) {
            st.k_q80 = c.take<uint8_t>(rows * k80_row);
            st.v_q51 = c.take<uint8_t>(rows * q51_row);
        } else if (st.kv_q4 && !kv_disk) {
            st.k_q4 = c.take<uint8_t>(rows * q4_row);
            st.v_q4 = c.take<uint8_t>(rows * q4_row);
        } else if (kv_disk != nullptr && st.kv_fp4) {
            // Pull P bytes from each of N layers to the front. Metadata j starts at
            // old_base[j] + (N-j)*P. Its end is the start of metadata j+1, including
            // the original padding. The final layer and the arena end stay fixed.
            const uint64_t payload = (uint64_t) p.slots *
                    basalt::kernels::kv_block_bytes(s, basalt::kernels::kKvQ4);
            if (kv_disk_layer == 0) {
                Cursor pool{static_cast<uint8_t*>(base)};
                const uint64_t pool_rows = rows * pool_layers;
                st.k_q4 = pool.take<uint8_t>(pool_rows*q4_row);
                st.v_q4 = pool.take<uint8_t>(pool_rows*q4_row);
                if (pool.used != payload * pool_layers || align_up16(payload) != payload) {
                    basalt::log::error("basalt", "MFlashKV shared pool alignment mismatch");
                    return 0;
                }
            } else {
                st.k_q4 = share_rope->k_q4;
                st.v_q4 = share_rope->v_q4;
            }
            // Keep the per-layer byte count and scratch capacity unchanged.
            c.p += (pool_layers - 1 - kv_disk_layer) * payload;
            c.take_bytes(payload);
        } else if (st.kv_int8) {   // st, not the global: the drafter's ring is INT8 under --kv k8v4 too
            st.k_q = c.take<int8_t>(rows * s.head_dim);
            st.v_q = c.take<int8_t>(rows * s.head_dim);
            st.k_scale = c.take<uint16_t>(rows * (s.head_dim / basalt::kernels::KV_Q8_GROUP));
            st.v_scale = c.take<uint16_t>(rows * (s.head_dim / basalt::kernels::KV_Q8_GROUP));
        } else {
            st.k_pool = c.take<uint16_t>(rows * s.head_dim);
            st.v_pool = c.take<uint16_t>(rows * s.head_dim);
        }
    }
    st.page_table = p.mode == 0 ? identity_page_table(pages, st.page_mul) : c.take<int32_t>((uint64_t) pages);
    if (st.page_table == nullptr) {
        basalt::log::error("basalt", "QSA state: no device memory for the %lld-page table", (long long) pages);
        qsa_state_release(st);
        return 0;
    }
    st.n_pages = pages;
    st.max_cells = max_cells;
    st.map = basalt::kernels::KvStreamMap{};
    st.map.page_table = st.page_table;
    st.map.n_blocks = pages;
    st.map.n_slots = p.slots;
    if (p.mode == 1) {
        st.map.slot_block = c.take<int32_t>((uint64_t) p.slots);
        st.map.slot_stamp = c.take<int32_t>((uint64_t) p.slots);
        st.map.slot_ref = c.take<int32_t>((uint64_t) p.slots);
        st.map.miss_block = c.take<int32_t>((uint64_t) p.slots);
        st.map.miss_slot = c.take<int32_t>((uint64_t) p.slots);
        st.map.ctl = c.take<int32_t>((uint64_t) basalt::kernels::kKvCtlInts);
    }
    st.idx_tail = c.take<float>((uint64_t) (s.idx_block - 1) * s.idx_dim);
    st.idx_dead = c.take<float>((uint64_t) s.idx_dim);
    st.idx_pooled_rows = p.pooled_rows;
    if (!elastic) {
        if (p.mode == 1 && !ring_cells && st.kv_fp4 && qsa_index_tiered(max_cells)) {
            auto* idx = new DiskIndex();
            if (!idx->open(qsa_index_prefix(max_cells),uint64_t(p.pooled_rows)*s.idx_dim*sizeof(float))) {
                delete idx;
                basalt::log::error("basalt", "cannot back CUDA FP32 index tier");
                return 0;
            }
            st.disk_index=idx;
            if (auto n=hint_rows(p.pooled_rows,s.idx_dim,max_cells)) {
                auto& hint=idx->hint;
                hint.first=int(idx->prefix/512);
                hint.capacity=hint.first+int(n);
                hint.bits=hint_bits();
                if (idx->gpu) {
                    std::string err;
                    idx->packed_bytes=uint64_t(n)*16*hint.bits;
                    if (!idx->packed.open(idx->packed_bytes,err,1)) {
                        basalt::log::error("basalt","reserve packed TP2 selector: %s",err.c_str());
                        delete idx;
                        st.disk_index=nullptr;
                        return 0;
                    }
                    hint.words=reinterpret_cast<unsigned*>(idx->packed.data());
                } else {
                    hint.words=c.take<unsigned>(uint64_t(n)*4*hint.bits);
                }
                hint.scale_error=c.take<float>(uint64_t(n)*2);
                hint.end=st.map.ctl+13;
            }
            st.idx_pooled=reinterpret_cast<float*>(idx->addr);
            if (kv_disk_layer==0)
                basalt::log::info("basalt", "QSA_INDEX fp32 layers=%d gpu_mib=%d host_mib=%d",
                                  int(pool_layers),int((idx->prefix*pool_layers)>>20),
                                  int(((idx->total-idx->prefix)*pool_layers)>>20));
        } else {
            st.idx_pooled = c.take<float>((uint64_t) p.pooled_rows * s.idx_dim);
        }
        st.idx_pooled_stride = s.idx_dim;
        st.idx_pooled_arena = nullptr;
    }
    st.idx_block_pos = c.take<int32_t>(1);
    if (share_rope != nullptr) {
        st.cos_tab = share_rope->cos_tab;
        st.sin_tab = share_rope->sin_tab;
    } else if (!elastic && !st.disk_index && !(kv_disk && st.kv_fp4)) {
        st.cos_tab = c.take<float>((uint64_t) max_cells * (s.n_rot / 2));
        st.sin_tab = c.take<float>((uint64_t) max_cells * (s.n_rot / 2));
    }
    st.step = c.take<int32_t>((uint64_t) basalt::kernels::kStepCount);
    st.pos_dev = c.take<int32_t>((uint64_t) s.n_head);
    if ((kv_disk || st.disk_index) && c.used > qsa_state_bytes(g, max_cells, share_rope == nullptr, 0)) {
        basalt::log::error("basalt", "streamed layer metadata exceeds its reserved span");
        return 0;
    }
    // the pinned staging the uploads copy FROM - see the note on `host_step` in the header
    if (cudaHostAlloc((void**) &st.host_step, basalt::kernels::qsa_step_bytes(),
                      cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
        cudaHostAlloc((void**) &st.host_pos, (size_t) s.n_head * 4, cudaHostAllocMapped | cudaHostAllocPortable) !=
            cudaSuccess) {
        qsa_state_release(st);
        return 0;   // the caller sees a zero byte count; a half-built state is worse than none
    }
    // KV streaming: the authoritative K/V of every cell, pinned and device-mapped, in the identity layout
    // (or a circular RAM ring when disk-backed INT8 KV is enabled).
    st.host = basalt::kernels::KvHostPools{};
    st.kv_disk = nullptr;
    st.kv_disk_layer = -1;
    if (p.mode != 0) {
        const int kv_fmt = st.kv_k8v5 ? basalt::kernels::kKvK8V5
                                       : st.kv_q4 ? basalt::kernels::kKvQ4
                                                  : st.kv_int8 ? basalt::kernels::kKvInt8 : basalt::kernels::kKvF16;
        // Disk-backed streaming: INT8 (codes + scales) or FP16 (raw unquantized K/V) blocks in the host ring.
        const bool disk_mode = (p.mode == 1 && kv_disk != nullptr && (!st.kv_q4 || st.kv_fp4) && !st.kv_hybrid && !st.kv_k8v5);
        const int64_t host_blocks = disk_mode ? kv_disk->ring_blocks() : pages;
        const uint64_t hrows = (uint64_t) host_blocks * s.n_head_kv * s.page_size;
        const uint64_t bytes = disk_mode
            ? (uint64_t) host_blocks * basalt::kernels::kv_block_bytes(s, kv_fmt) + 4 * 256
            : qsa_state_host_bytes(g, max_cells, ring_cells);
        uint8_t* h = nullptr;
        uint8_t* d = nullptr;
        const bool ram_vmm = st.disk_index && !kv_disk && p.mode == 1 && st.kv_fp4 &&
            max_cells == 262144 && s.n_head_kv == 1 && s.head_dim == 256 && hrows == 262144 &&
            q4_row == 144 && bytes == 2 * hrows * q4_row + 4 * 256;
        if (ram_vmm) {
            // Two 36 MiB arrays are individually aligned, so this fixed
            // geometry needs no inter-array padding. Host VMM maps the
            // physical pages to this GPU and to the CPU at the same VA.
            auto& owner = *st.disk_index;
            if (ram_resize_enabled()) {
                if (owner.reserve_kv()) h = d = owner.kv_host;
            } else h = d = owner.kv_host = vmm::alloc_host(2 * hrows * q4_row, owner.kv_mapped, false);
            if (!h || owner.kv_mapped < 2 * hrows * q4_row) {
                qsa_state_release(st);
                basalt::log::error("basalt", "cannot allocate the NVFP4 RAM KV mapping");
                return 0;
            }
            if (kv_disk_layer == 0)
                basalt::log::info("basalt", owner.elastic_host ? "RAM_KV_RESERVE layers=%d virtual=%llu initial_mib=40" : "RAM_KV_VMM layers=%d bytes=%llu",
                                  int(pool_layers), (unsigned long long)(owner.kv_mapped * pool_layers));
        } else if (cudaHostAlloc((void**) &h, bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
                   cudaHostGetDevicePointer((void**) &d, h, 0) != cudaSuccess) {
            if (h != nullptr) cudaFreeHost(h);
            qsa_state_release(st);
            // the driver may pin only a small amount of host memory in all, which is less than a long context of
            // 8-bit KV needs
            if (p.mode == 1) basalt::log::error("basalt", "KV streaming: cannot pin %.2f GiB of RAM for a layer's KV copy "
                                 "(%.2f GiB pinned so far) - lower the context, or run without --kv-resident)", (double) bytes / 1073741824.0,
                                 (double) g_kv_host_bytes / 1073741824.0);
            return 0;
        }
        st.host_pinned = ram_vmm ? nullptr : h;
        g_kv_host_bytes += ram_vmm ? st.disk_index->kv_mapped : bytes;
        Cursor hc{d};
        if (st.kv_k8v5) {
            st.host.k_q80 = hc.take<uint8_t>(hrows * k80_row);
            st.host.v_q51 = hc.take<uint8_t>(hrows * q51_row);
        } else if (st.kv_q4 && !disk_mode) {
            st.host.k_q4 = hc.take<uint8_t>(hrows * q4_row);
            st.host.v_q4 = hc.take<uint8_t>(hrows * q4_row);
            if (ram_vmm && hc.used > st.disk_index->kv_mapped) {
                qsa_state_release(st);
                return 0;
            }
        } else if (st.kv_int8 || (disk_mode && st.kv_fp4)) {
            const int stride=st.kv_fp4?s.head_dim/2:s.head_dim;
            const int groups=st.kv_fp4?s.head_dim/32:s.head_dim/basalt::kernels::KV_Q8_GROUP;
            st.host.k_q = hc.take<int8_t>(hrows * stride);
            st.host.v_q = hc.take<int8_t>(hrows * stride);
            st.host.k_scale = hc.take<uint16_t>(hrows * groups);
            st.host.v_scale = hc.take<uint16_t>(hrows * groups);
            if (disk_mode) {
                st.host.ring_blocks = host_blocks;
                // NVFP4 tail shares the same split representation as the disk staging window.
                if (st.kv_fp4) {
                    st.host.k_q4=reinterpret_cast<uint8_t*>(st.host.k_q);
                    st.host.v_q4=reinterpret_cast<uint8_t*>(st.host.v_q);
                }
                Cursor hh{h};
                int8_t* h_kq = hh.take<int8_t>(hrows * stride);
                int8_t* h_vq = hh.take<int8_t>(hrows * stride);
                uint16_t* h_ks = hh.take<uint16_t>(hrows * groups);
                uint16_t* h_vs = hh.take<uint16_t>(hrows * groups);
                std::string kerr;
                if (!kv_disk->register_layer(kv_disk_layer, h_kq, h_vq, h_ks, h_vs, kerr)) {
                    basalt::log::error("basalt", "kv_disk: register_layer(%d): %s", kv_disk_layer, kerr.c_str());
                    qsa_state_release(st);
                    return 0;
                }
                st.kv_disk = kv_disk;
                st.kv_disk_layer = kv_disk_layer;
            }
        } else {
            st.host.k_pool = hc.take<uint16_t>(hrows * s.head_dim);
            st.host.v_pool = hc.take<uint16_t>(hrows * s.head_dim);
            if (disk_mode) {
                // FP16 disk ring: raw FP16 K/V blocks, no scales (the ring holds `host_blocks` blocks of K then V)
                st.host.ring_blocks = host_blocks;
                Cursor hh{h};
                uint16_t* h_kp = hh.take<uint16_t>(hrows * s.head_dim);
                uint16_t* h_vp = hh.take<uint16_t>(hrows * s.head_dim);
                std::string kerr;
                if (!kv_disk->register_layer(kv_disk_layer, reinterpret_cast<int8_t*>(h_kp),
                                             reinterpret_cast<int8_t*>(h_vp), nullptr, nullptr, kerr)) {
                    basalt::log::error("basalt", "kv_disk: register_layer(%d): %s", kv_disk_layer, kerr.c_str());
                    qsa_state_release(st);
                    return 0;
                }
                st.kv_disk = kv_disk;
                st.kv_disk_layer = kv_disk_layer;
            }
        }
    }
    // THE ROPE TABLE IS BUILT ON THE HOST IN FLOAT64 and uploaded once, because the reference computes its
    // frequencies in float64 and reproducing that on device means double-precision `pow`/`cos` that need not
    // agree with the host's libm.  A table shorter than the sequence would have the rotation read past it.
    // The process's rope scaling (none by default) is INSIDE the table - the rotation kernels cannot tell.
    if (share_rope == nullptr) {
        if (!elastic && st.cos_tab) {   // an elastic state's arena is filled from the table as it maps
            std::vector<float> hc((size_t) max_cells * (s.n_rot / 2)), hs((size_t) max_cells * (s.n_rot / 2));
            basalt::kernels::build_rope_table((int) s.n_rot, basalt::kernels::rope_scaling(), (int) max_cells,
                                              hc.data(), hs.data());
            basalt::core::device_copy(st.cos_tab, hc.data(), hc.size() * 4, cudaMemcpyHostToDevice);
            basalt::core::device_copy(st.sin_tab, hs.data(), hs.size() * 4, cudaMemcpyHostToDevice);
        }
        st.owns_rope = true;
        if (s.n_rot == 64 && st.cos_tab)   // registers the table in mrope.hpp (native/prompt kernels compute angles on device via rope_table_for)
            basalt::kernels::rope_table_set(st.cos_tab, st.sin_tab, (int) max_cells, basalt::kernels::rope_scaling());
    }
    // a whole state's page table is the shared IDENTITY (identity_page_table), the simplest legal mapping; a streamed
    // state starts with nothing resident (lazy slots reset in slot_state_remap once backed), a ring at `block % n_slots`.
    if (p.mode == 1) {
        if (st.kv_disk && st.kv_fp4) basalt::kernels::mf_init_map(st.map, st.kv_disk_layer, kv_disk->dev_for_layer(kv_disk_layer).doorbell);
        if (!g_kv_lazy) basalt::kernels::kv_stream_reset(st.map, nullptr);
    } else if (p.mode == 2) {
        basalt::kernels::kv_ring_table(st.page_table, pages, p.slots, nullptr);
    }
    cudaDeviceSynchronize();
    return c.used;
}

void qsa_set_kv_elastic(int64_t floor_cells) { g_kv_elastic = floor_cells > 0 ? floor_cells : 0; }
int64_t qsa_kv_elastic() { return g_kv_elastic; }
void qsa_set_kv_lazy(bool lazy) { g_kv_lazy = lazy; }
void qsa_set_kv_external(bool external) { g_kv_external = external; }
bool qsa_kv_external() { return g_kv_external; }
void qsa_set_kv_group(QsaKvGroup* group) { g_kv_group = group; }

void qsa_state_release(QsaState& st) {
    if (st.kv_disk && st.kv_fp4) basalt::kernels::mf_destroy_map(st.map);
    delete st.disk_index;
    st.disk_index=nullptr;
    delete st.kv_arena;
    st.kv_arena = nullptr;
    st.idx_pooled_arena = nullptr;
    if (st.host_step != nullptr) { cudaFreeHost(st.host_step); st.host_step = nullptr; }
    if (st.host_pos != nullptr) { cudaFreeHost(st.host_pos); st.host_pos = nullptr; }
    if (st.host_pinned != nullptr) {
        cudaFreeHost(st.host_pinned);
        st.host_pinned = nullptr;
        st.host = basalt::kernels::KvHostPools{};
    }
}

void qsa_state_zero(const QsaState& st, const ModelGeometry& g, void* stream) {
    const QsaShapes s = qsa_shapes(g);
    cudaStream_t cs = (cudaStream_t) stream;
    // elastic: only the backed pages in mode 0; mode 1's VRAM K/V pool always holds st.n_slots pages
    const int64_t pages = st.kv_mode != 0 ? st.n_slots
                        : st.kv_group != nullptr ? st.kv_group->cells() / s.page_size
                        : st.kv_arena != nullptr ? st.kv_arena->cells() / s.page_size : st.n_slots;
    const size_t rows = (size_t) pages * s.n_head_kv * s.page_size;
    // an array of `row` bytes a row: contiguous, or a tenant of the session's range (one page's bytes every page_mul pages')
    const auto clear = [&](void* at, size_t row) {
        // Each layer resets its own page table below. Never clear a physical
        // slot owned by another layer. An invalidated page is refilled in full.
        if (pages <= 0 || (st.kv_disk != nullptr && st.kv_fp4)) return;
        if (st.page_mul > 1 && st.kv_group != nullptr)
            cudaMemset2DAsync(at, (size_t) st.page_mul * s.n_head_kv * s.page_size * row, 0, (size_t) s.n_head_kv * s.page_size * row,
                              (size_t) pages, cs);
        else cudaMemsetAsync(at, 0, rows * row, cs);
    };
    if (st.kv_hybrid) {
        clear(st.k_q, s.head_dim);
        clear(st.k_scale, s.head_dim / basalt::kernels::KV_Q8_GROUP * 2);
        clear(st.v_q4, basalt::kernels::kv_q4_bytes_per_head((int) s.head_dim));
    } else if (st.kv_k8v5) {
        clear(st.k_q80, basalt::kernels::kv_k8v5_key_bytes_per_head((int) s.head_dim));
        clear(st.v_q51, basalt::kernels::kv_k8v5_value_bytes_per_head((int) s.head_dim));
    } else if (st.kv_q4) {
        clear(st.k_q4, basalt::kernels::kv_q4_bytes_per_head((int) s.head_dim));
        clear(st.v_q4, basalt::kernels::kv_q4_bytes_per_head((int) s.head_dim));
    } else if (st.kv_int8) {
        clear(st.k_q, s.head_dim);
        clear(st.v_q, s.head_dim);
        clear(st.k_scale, s.head_dim / basalt::kernels::KV_Q8_GROUP * 2);
        clear(st.v_scale, s.head_dim / basalt::kernels::KV_Q8_GROUP * 2);
    } else {
        clear(st.k_pool, s.head_dim * 2);
        clear(st.v_pool, s.head_dim * 2);
    }
    // A streamed state starts over with nothing resident. Its host copy is not cleared (GBs over PCIe per new
    // conversation): no reader names a cell before this sequence has written it, and a block copied in whole
    // carries the unwritten cells past the end, which nothing reads.
    if (st.kv_mode == 1) basalt::kernels::kv_stream_reset(st.map, stream);
    if (st.kv_disk != nullptr) st.kv_disk->rewind_blocks(st.kv_disk_layer, 0);
    cudaMemsetAsync(st.idx_tail, 0, (size_t) (s.idx_block - 1) * s.idx_dim * 4, cs);
    cudaMemsetAsync(st.idx_dead, 0, (size_t) s.idx_dim * 4, cs);
    // elastic: the pooled rows of the backed pages and the spare rows past them (mapping more zeroes the rest)
    const KvArena* pooled_in = st.idx_pooled_arena;   // exact arena owning idx_pooled (kv_group even for 1-layer stages)
    const int64_t pooled_rows =
        pooled_in != nullptr ? (pooled_in->cells() > 0 ? std::min(st.idx_pooled_rows, pooled_in->cells() / s.idx_block + 2) : 0)
                             : st.idx_pooled_rows;
    if (st.disk_index && st.disk_index->gpu && st.disk_index->prefix_backed()<st.disk_index->prefix) {
        const auto& idx=*st.disk_index;
        cudaMemsetAsync(idx.addr,0,idx.prefix_backed(),cs);
        const auto bytes=uint64_t(pooled_rows)*s.idx_dim*4;
        if (bytes>idx.prefix) cudaMemsetAsync(idx.addr+idx.prefix,0,bytes-idx.prefix,cs);
    } else if (pooled_rows > 0)
        cudaMemset2DAsync(st.idx_pooled, (size_t) st.idx_pooled_stride * 4, 0, (size_t) s.idx_dim * 4, (size_t) pooled_rows, cs);
}

namespace {
// The prompt-time state's layout, the pool part as qsa_state_init's whole-in-VRAM one
uint64_t qsa_prompt_layout(const ModelGeometry& g, int64_t max_cells, uint8_t* base, QsaState& st) {
    const QsaShapes s = qsa_shapes(g);
    const int64_t pages = (max_cells + s.page_size - 1) / s.page_size;
    Cursor c{base};
    st = QsaState{};
    st.kv_int8 = g_kv_int8 && !g_kv_q4;
    st.kv_q4 = g_kv_q4;
    st.kv_fp4 = g_kv_q4 && g_kv_fp4;
    if (g_kv_hybrid) {
        st.kv_hybrid = true;
        st.kv_int8 = false;
        st.kv_q4 = false;
    }
    if (g_kv_k8v5) {
        st.kv_k8v5 = true;
        st.kv_int8 = false;
        st.kv_q4 = false;
    }
    st.kv_rot = st.kv_q4 || st.kv_k8v5;
    st.kv_mode = 0;
    st.n_slots = pages;
    const uint64_t rows = (uint64_t) pages * s.n_head_kv * s.page_size;
    const uint64_t q4_row = basalt::kernels::kv_q4_bytes_per_head((int) s.head_dim);
    const uint64_t k80_row = basalt::kernels::kv_k8v5_key_bytes_per_head((int) s.head_dim);
    const uint64_t q51_row = basalt::kernels::kv_k8v5_value_bytes_per_head((int) s.head_dim);
    const uint64_t scales = rows * (s.head_dim / basalt::kernels::KV_Q8_GROUP);
    if (st.kv_hybrid) {
        st.k_q = c.take<int8_t>(rows * s.head_dim);
        st.k_scale = c.take<uint16_t>(scales);
        st.v_q4 = c.take<uint8_t>(rows * q4_row);
    } else if (st.kv_k8v5) {
        st.k_q80 = c.take<uint8_t>(rows * k80_row);
        st.v_q51 = c.take<uint8_t>(rows * q51_row);
    } else if (st.kv_q4) {
        st.k_q4 = c.take<uint8_t>(rows * q4_row);
        st.v_q4 = c.take<uint8_t>(rows * q4_row);
    } else if (st.kv_int8) {
        st.k_q = c.take<int8_t>(rows * s.head_dim);
        st.v_q = c.take<int8_t>(rows * s.head_dim);
        st.k_scale = c.take<uint16_t>(scales);
        st.v_scale = c.take<uint16_t>(scales);
    } else {
        st.k_pool = c.take<uint16_t>(rows * s.head_dim);
        st.v_pool = c.take<uint16_t>(rows * s.head_dim);
    }
    st.page_table = c.take<int32_t>((uint64_t) pages);
    st.n_pages = pages;
    st.max_cells = max_cells;
    st.map.page_table = st.page_table;
    st.map.n_blocks = pages;
    st.map.n_slots = pages;
    st.idx_tail = c.take<float>((uint64_t) (s.idx_block - 1) * s.idx_dim);
    st.idx_dead = c.take<float>((uint64_t) s.idx_dim);
    st.idx_pooled_rows = max_cells / s.idx_block + 2;
    st.idx_pooled = c.take<float>((uint64_t) st.idx_pooled_rows * s.idx_dim);
    st.idx_pooled_stride = s.idx_dim;
    st.idx_block_pos = c.take<int32_t>(1);
    return c.used;
}
}  // namespace

uint64_t qsa_prompt_state_bytes(const ModelGeometry& g, int64_t max_cells) {
    QsaState st;
    return align_up16(qsa_prompt_layout(g, max_cells, reinterpret_cast<uint8_t*>(uint64_t{1} << 20), st)) + 256;
}

uint64_t qsa_prompt_state_carve(const ModelGeometry& g, int64_t max_cells, void* base, QsaState& st) {
    return qsa_prompt_layout(g, max_cells, (uint8_t*) base, st);
}

void qsa_prompt_state_clear(const QsaState& st, const ModelGeometry& g, void* stream) {
    qsa_state_zero(st, g, stream);
    basalt::kernels::kv_ring_table(st.page_table, st.n_pages, st.n_slots, stream);   // n_slots == n_pages: the identity
}

bool qsa_state_copy_cells(QsaState& dst, const QsaState& src, const ModelGeometry& g, int64_t cell0, int64_t cell1,
                          const DeviceCopy& copy, std::string& err, const DeviceCopy2D& copy_2d) {
    if(src.kv_disk || dst.kv_disk) return false; // disk ring is not a linear host pool
    const QsaShapes s = qsa_shapes(g);
    if (dst.kv_mode == 2 || src.kv_mode == 2 || (dst.kv_mode == 1 && !dst.host.present()) ||
        (src.kv_mode == 1 && !src.host.present()) || dst.kv_int8 != src.kv_int8 || dst.kv_q4 != src.kv_q4 ||
        dst.kv_hybrid != src.kv_hybrid || dst.kv_k8v5 != src.kv_k8v5) {
        err = "a QSA state copy needs two states of one format, each whole in VRAM or streamed";
        return false;
    }
    if (cell0 < 0 || cell1 < cell0 || cell1 > dst.max_cells || cell1 > src.max_cells) {
        err = "a QSA state copy past a state's cells";
        return false;
    }
    if (cell1 == cell0) return true;
    // the pools, page by page: each array holds a page's rows (kv heads x page cells) back to back
    const uint64_t pr = (uint64_t) s.n_head_kv * s.page_size;
    const uint64_t code = pr * s.head_dim, scale = pr * (s.head_dim / basalt::kernels::KV_Q8_GROUP) * 2;
    const uint64_t q4 = pr * basalt::kernels::kv_q4_bytes_per_head((int) s.head_dim);
    const uint64_t k80 = pr * basalt::kernels::kv_k8v5_key_bytes_per_head((int) s.head_dim);
    const uint64_t q51 = pr * basalt::kernels::kv_k8v5_value_bytes_per_head((int) s.head_dim);
    // a streamed state's cells are its host copy, which has the identity layout of a whole pool; a non-streamed
    // elastic grouped state (QsaKvGroup, page_mul > 1) stores logical page p at offset p * page_mul * page_bytes
    const bool dh = dst.kv_mode == 1, sh = src.kv_mode == 1;
    const uint64_t dst_mul = (!dh && dst.page_mul > 1 && dst.kv_group != nullptr) ? (uint64_t) dst.page_mul : 1;
    const uint64_t src_mul = (!sh && src.page_mul > 1 && src.kv_group != nullptr) ? (uint64_t) src.page_mul : 1;
    struct Arr { void* d; const void* s; uint64_t page; };
    std::vector<Arr> arrs;
    if (src.kv_hybrid) arrs = {{dst.k_q, src.k_q, code}, {dst.k_scale, src.k_scale, scale}, {dst.v_q4, src.v_q4, q4}};
    else if (src.kv_k8v5)
        arrs = {{dh ? dst.host.k_q80 : dst.k_q80, sh ? src.host.k_q80 : src.k_q80, k80},
                {dh ? dst.host.v_q51 : dst.v_q51, sh ? src.host.v_q51 : src.v_q51, q51}};
    else if (src.kv_q4)
        arrs = {{dh ? dst.host.k_q4 : dst.k_q4, sh ? src.host.k_q4 : src.k_q4, q4},
                {dh ? dst.host.v_q4 : dst.v_q4, sh ? src.host.v_q4 : src.v_q4, q4}};
    else if (src.kv_int8)
        arrs = {{dh ? dst.host.k_q : dst.k_q, sh ? src.host.k_q : src.k_q, code},
                {dh ? dst.host.v_q : dst.v_q, sh ? src.host.v_q : src.v_q, code},
                {dh ? dst.host.k_scale : dst.k_scale, sh ? src.host.k_scale : src.k_scale, scale},
                {dh ? dst.host.v_scale : dst.v_scale, sh ? src.host.v_scale : src.v_scale, scale}};
    else
        arrs = {{dh ? dst.host.k_pool : dst.k_pool, sh ? src.host.k_pool : src.k_pool, code * 2},
                {dh ? dst.host.v_pool : dst.v_pool, sh ? src.host.v_pool : src.v_pool, code * 2}};
    const int64_t p0 = cell0 / s.page_size, p1 = (cell1 + s.page_size - 1) / s.page_size;
    bool ok = true;
    for (const Arr& a : arrs) {
        const size_t dst_pitch = (size_t) (a.page * dst_mul);
        const size_t src_pitch = (size_t) (a.page * src_mul);
        uint8_t* dp = (uint8_t*) a.d + (size_t) p0 * dst_pitch;
        const uint8_t* sp = (const uint8_t*) a.s + (size_t) p0 * src_pitch;
        if (dst_mul == 1 && src_mul == 1) {
            ok = ok && copy(dp, sp, (uint64_t) (p1 - p0) * a.page);
        } else if (copy_2d) {
            ok = ok && copy_2d(dp, dst_pitch, sp, src_pitch, (size_t) a.page, (size_t) (p1 - p0));
        } else {
            for (int64_t p = 0; ok && p < p1 - p0; ++p)
                ok = copy(dp + (size_t) p * dst_pitch, sp + (size_t) p * src_pitch, a.page);
        }
    }
    // the pooled keys of the blocks the cells reach and the spare row after them, the tail, the spare, the block position
    const uint64_t row = (uint64_t) s.idx_dim * 4;
    const int64_t r0 = cell0 / s.idx_block;
    const int64_t r1 = std::min<int64_t>({cell1 / s.idx_block + 2, dst.idx_pooled_rows, src.idx_pooled_rows});
    if (r1 > r0) {
        float* dp = dst.idx_pooled + (size_t) r0 * dst.idx_pooled_stride;
        const float* sp = src.idx_pooled + (size_t) r0 * src.idx_pooled_stride;
        const size_t dpitch = (size_t) dst.idx_pooled_stride * 4, spitch = (size_t) src.idx_pooled_stride * 4;
        if (dpitch == row && spitch == row) ok = ok && copy(dp, sp, (uint64_t) (r1 - r0) * row);
        else if (copy_2d) ok = ok && copy_2d(dp, dpitch, sp, spitch, (size_t) row, (size_t) (r1 - r0));
        else
            for (int64_t r = 0; ok && r < r1 - r0; ++r)
                ok = copy((uint8_t*) dp + (size_t) r * dpitch, (const uint8_t*) sp + (size_t) r * spitch, row);
    }
    ok = ok && copy(dst.idx_tail, src.idx_tail, (uint64_t) (s.idx_block - 1) * row) &&
         copy(dst.idx_dead, src.idx_dead, row) && copy(dst.idx_block_pos, src.idx_block_pos, 4);
    if (!ok) err = "a QSA state copy could not be queued";
    return ok;
}

basalt::kernels::QsaAttnPools qsa_attn_pools(const QsaState& st) {
    basalt::kernels::QsaAttnPools pools;
    pools.page_table = st.page_table;
    if (st.kv_hybrid) { pools.k_q = st.k_q; pools.k_scale = st.k_scale; pools.v_q4 = st.v_q4; }
    else if (st.kv_k8v5) { pools.k_q80 = st.k_q80; pools.v_q51 = st.v_q51; }
    else if (st.kv_q4) { pools.k_q4 = st.k_q4; pools.v_q4 = st.v_q4; pools.kv_fp4 = st.kv_fp4; }
    else if (st.kv_int8) { pools.k_q = st.k_q; pools.v_q = st.v_q; pools.k_scale = st.k_scale; pools.v_scale = st.v_scale; }
    else { pools.k_pool = st.k_pool; pools.v_pool = st.v_pool; }
    return pools;
}

void qsa_kv_resolve(const QsaState& st, const ModelGeometry& g, const int32_t* ids, const int32_t* steps, int64_t n_q,
                    int64_t cap, void* stream) {
    if (st.kv_mode != 1) return;
    if (st.kv_disk != nullptr) {
        basalt::kernels::kv_stream_resolve_disk(st.map, qsa_attn_pools(st), st.host,
                                                st.kv_disk->dev_for_layer(st.kv_disk_layer), st.kv_disk_layer, ids,
                                                steps, n_q, cap, qsa_shapes(g), stream);
        return;
    }
    basalt::kernels::kv_stream_resolve(st.map, qsa_attn_pools(st), st.host, qsa_kv_format(st), ids, steps, n_q, cap,
                                       qsa_shapes(g), stream);
}

uint64_t qsa_buffers_bytes(const ModelGeometry& g, int64_t max_cells) {    const QsaShapes s = qsa_shapes(g);    const int64_t cap = basalt::kernels::qsa_selection_capacity(s);    const int64_t max_blocks = max_cells / s.idx_block + 2;    uint64_t n = 0;    n += (uint64_t) q8k_bytes(g.n_embd);    n += (uint64_t) (g.n_embd / 32) * 34;
// block_q8_0
n += (uint64_t) g.n_embd * 2;    n += (uint64_t) g.n_head * 2 * g.head_dim * 4;    n += (uint64_t) g.n_head * g.head_dim * 4;    n += (uint64_t) g.n_head_kv * g.head_dim * 4 * 2;    n += (uint64_t) g.idx_key_dim * 4;    n += (uint64_t) g.idx_q_heads * g.idx_key_dim * 4;    n += (uint64_t) max_blocks * 4;    n += (uint64_t) cap * 4;    n += (uint64_t) cap * g.n_head_kv * g.head_dim * 2 * 2;    n += (uint64_t) g.n_head * g.head_dim * 4;
// attn
n += (uint64_t) g.n_head * g.head_dim * 2;
// attn16
n += (uint64_t) g.n_head * g.head_dim * 4;
// attn32
n += (uint64_t) q8k_bytes(g.n_head * g.head_dim);
// attn_q8k
n += basalt::kernels::qsa_decode_attn_scratch_floats(cap, s) * 4 + 16;
// attn_scratch
return align_up16(n) + 256;}
uint64_t qsa_buffers_init(const ModelGeometry& g, int64_t max_cells, void* base, QsaBuffers& b) {    const QsaShapes s = qsa_shapes(g);    const int64_t cap = basalt::kernels::qsa_selection_capacity(s);    const int64_t max_blocks = max_cells / s.idx_block + 2;    Cursor c{(uint8_t*) base};    b.x_q8k = c.take_bytes(q8k_bytes(g.n_embd));    b.x_q8_0 = c.take_bytes((uint64_t) (g.n_embd / 32) * 34);    b.x_bf16 = c.take<uint16_t>((uint64_t) g.n_embd);    b.q_full = c.take<float>((uint64_t) g.n_head * 2 * g.head_dim);    b.qcur = c.take<float>((uint64_t) g.n_head * g.head_dim);    b.kcur = c.take<float>((uint64_t) g.n_head_kv * g.head_dim);    b.vcur = c.take<float>((uint64_t) g.n_head_kv * g.head_dim);    b.idx_raw = c.take<float>((uint64_t) g.idx_key_dim);    b.q_idx = c.take<float>((uint64_t) g.idx_q_heads * g.idx_key_dim);    b.cell_scores = c.take<float>((uint64_t) max_blocks);    b.ids = c.take<int32_t>((uint64_t) cap);    b.k_scratch = c.take<uint16_t>((uint64_t) cap * g.n_head_kv * g.head_dim);    b.v_scratch = c.take<uint16_t>((uint64_t) cap * g.n_head_kv * g.head_dim);    b.attn = c.take<float>((uint64_t) g.n_head * g.head_dim);    b.attn16 = c.take<uint16_t>((uint64_t) g.n_head * g.head_dim);    b.attn32 = c.take<float>((uint64_t) g.n_head * g.head_dim);    b.attn_q8k = c.take_bytes(q8k_bytes(g.n_head * g.head_dim));    b.attn_scratch = c.take<float>(basalt::kernels::qsa_decode_attn_scratch_floats(cap, s));    return c.used;}

}  // namespace basalt::core
