#include "prompt_pages.hpp"
#include "tp_predict.hpp"
#include "basalt/models/qwen4exp/kernels/index_filter.hpp"
#include <chrono>
#include "basalt/models/qwen4exp/kernels/kv_disk.hpp"
// src/models/qwen4exp/kernels/kv_stream.cu - see include/basalt/models/qwen4exp/kernels/kv_stream.hpp.
#include "mixed.cuh"
#include "kv_stream_resolve.cuh"
#include <mflashkv/lru/cuda.hpp>
#include "cluster_lru.hpp"
#include <mutex>
#include <map>
#include <memory>
#include <algorithm>
#include <cstdlib>
#include "gpu_ring.cuh"
#include "write_nvfp4.cuh"

namespace basalt::kernels {
namespace {

// Grid (chunks, queries): block (c, q) walks chunk c of query q's ids.
__global__ void __launch_bounds__(RT) resolve_kernel(KvStreamMap m, const int32_t* __restrict__ ids,
                                                     const int32_t* __restrict__ steps, int cap, int page_size) {
    pdl_launch_dependents();
    pdl_wait();
    resolve_part(m, ids + (long long) blockIdx.y * cap, steps + (long long) blockIdx.y * kStepCount, 1, cap, page_size,
                 (int) blockIdx.x, (int) gridDim.x, (int) (gridDim.x * gridDim.y));
}

// Blocks blk, blk + nblk, ... of a copy: each copies one missed block's runs from the host copy into its slot, 16 B
// per thread.
__device__ void copy_misses(const KvStreamMap& m, const Runs& r, int blk, int nblk) {
    const int need = m.ctl[2];
    for (int k = blk; k < need; k += nblk) {
        const long long b = m.miss_block[k], sl = m.miss_slot[k];
        for (int a = 0; a < r.n; ++a) {
            const uint4* src = reinterpret_cast<const uint4*>(r.src[a] + b * r.len[a]);
            uint4* dst = reinterpret_cast<uint4*>(r.dst[a] + sl * r.len[a]);
            for (int i = threadIdx.x; i < r.len[a] / 16; i += blockDim.x) dst[i] = src[i];
        }
    }
}

__global__ void copy_kernel(KvStreamMap m, Runs r) {
    pdl_launch_dependents();
    pdl_wait();
    copy_misses(m, r, blockIdx.x, gridDim.x);
}

// Grid (chunks, segments): block (c, j) walks chunk c of segment j's rows, which resolve into its slot's map. A segment
// without a slot or rows, or a resident slot (null map), does nothing. The segments name distinct slots, so no two
// segments touch one map.
__global__ void __launch_bounds__(RT) resolve_seg_kernel(QsaSegTable t, const int32_t* __restrict__ ids,
                                                         const int32_t* __restrict__ steps, int cap, int page_size, int cut) {
    pdl_launch_dependents();
    pdl_wait();
    const QsaSeg sg = t.segs[blockIdx.y];
    if (sg.slot < 0 || sg.len <= 0) return;
    const KvStreamMap m = t.slots[sg.slot].map;
    if (m.ctl == nullptr) return;
    if(cut && sg.len>1 && ram_admission::eligible(t.slots[sg.slot])){
        // A wider verification group can hide more PCIe latency.
        const int adaptive=min(cut,sg.len<=4 ? 96 : sg.len<=6 ? 104 : 112);
        resolve_part<true>(m,ids+(long long)sg.first*cap,steps+(long long)sg.first*kStepCount,
                          sg.len,cap,page_size,blockIdx.x,gridDim.x,gridDim.x,adaptive);
        return;
    }
    resolve_part(m, ids + (long long) sg.first * cap, steps + (long long) sg.first * kStepCount, sg.len, cap, page_size,
                 (int) blockIdx.x, (int) gridDim.x, (int) gridDim.x);
}

// Grid (copy blocks, segments): segment blockIdx.y's misses into its slot's pool.
__global__ void copy_seg_kernel(QsaSegTable t, QsaShapes s) {
    pdl_launch_dependents();
    pdl_wait();
    const QsaSeg sg = t.segs[blockIdx.y];
    if (sg.slot < 0 || sg.len <= 0) return;
    const QsaSegSlot& sl = t.slots[sg.slot];
    if (sl.map.ctl == nullptr) return;
    const Runs r = sl.k_pool != nullptr ? runs_fp16(sl.pools(), sl.host, s)
                   : sl.k_q80 != nullptr ? runs_k8v5(sl.pools(), sl.host, s)
                   : sl.k_q4 != nullptr ? runs_q4(sl.pools(), sl.host, s)
                                        : runs_int8(sl.pools(), sl.host, s);
    copy_misses(sl.map, r, blockIdx.x, gridDim.x);
}

__global__ void reset_kernel(KvStreamMap m) {
    const long long i0 = (long long) blockIdx.x * blockDim.x + threadIdx.x, st = (long long) gridDim.x * blockDim.x;
    for (long long i = i0; i < m.n_blocks; i += st) m.page_table[i] = -1;
    for (long long i = i0; i < m.n_slots; i += st) {
        m.slot_block[i] = -1;
        m.slot_stamp[i] = -1;
        m.slot_ref[i] = 0;
    }
    if (i0 < kKvCtlInts) m.ctl[i0] = 0;
}

__global__ void ring_kernel(int32_t* table, long long n_blocks, long long n_slots) {
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < n_blocks;
         i += (long long) gridDim.x * blockDim.x)
        table[i] = (int32_t) (i % n_slots);
}

}  // namespace

cudaError_t mixed_route_stats(unsigned long long* out) {
    return cudaMemcpyFromSymbol(out,ram_routes,sizeof(ram_routes));
}

uint64_t kv_block_bytes(const QsaShapes& s, int fmt) {
    const uint64_t rows = (uint64_t) (s.n_head_kv * s.page_size);
    if (fmt == kKvK8V5) return rows * kv_k8v5_bytes_per_head((int) s.head_dim);
    if (fmt == kKvQ4) return rows * kv_q4_bytes_per_head((int) s.head_dim) * 2;
    return fmt == kKvInt8 ? rows * (uint64_t) s.head_dim * 2 + rows * (uint64_t) (s.head_dim / KV_Q8_GROUP) * 2 * 2
                : rows * (uint64_t) s.head_dim * 2 * 2;
}

bool kv_stream_reset(const KvStreamMap& m, void* stream, std::string* err) {
    reset_kernel<<<128, 256, 0, (cudaStream_t) stream>>>(m);
    return check("reset", err);
}

// Full index blocks below the rewind point are immutable. Leave their
// bounds usable without indexing a possibly overwritten partial block.
static __global__ void trim_index_hint(int* count, int limit) {
    if (*count > limit) *count = limit;
    if (count[1] > limit) count[1] = limit; // immutable prompt view (ctl[14])
    if (count[2] > limit) count[2] = limit; // short exact index (ctl[15])
}
bool kv_disk_rewind(const KvStreamMap& m, int64_t first, void* stream, std::string& err) {
    if (!m.page_table || first<0 || first>m.n_blocks) { err="invalid KV rewind"; return false; }
    if (first==m.n_blocks) return true;
    trim_index_hint<<<1,1,0,static_cast<cudaStream_t>(stream)>>>(m.ctl+13, int(first));
    if (!check("clip index hint", &err)) return false;
    if (cudaMemsetAsync(m.page_table+first, 0xff, (m.n_blocks-first)*sizeof(int32_t),
                        static_cast<cudaStream_t>(stream))!=cudaSuccess) {
        err="could not retire speculative disk pages";
        return false;
    }
    return true;
}

void kv_stream_resolve(const KvStreamMap& m, const QsaAttnPools& slots, const KvHostPools& host, int fmt,
                       const int32_t* ids, const int32_t* steps, int64_t n_q, int64_t cap, const QsaShapes& s,
                       void* stream) {
    if (n_q <= 0) return;
    if (s.n_head_kv * s.page_size * (s.head_dim / KV_Q8_GROUP) * 2 % 16 != 0) {
        basalt::log::error("basalt", "kv_stream: a block's scale run must be a multiple of 16 bytes");
        std::exit(1);
    }
    // one sweep step looks at RT consecutive slots `(hand + thread) % n_slots`; with fewer slots than RT two
    // threads see the same slot and may both take it for two different misses.  The engine never streams with fewer
    // than qsa_kv_resident_min() / page_size slots - 5,120 for an 8-row window, more as the window widens - so this
    // is a guard, not a limit.
    if (m.n_slots < kKvStreamMinSlots) {
        basalt::log::error("basalt", "kv_stream: %lld slots is fewer than the resolve block (%d): the clock sweep would take a "
                             "slot twice", (long long) m.n_slots, RT);
        std::exit(1);
    }
    launch_pdl(resolve_kernel, dim3((unsigned) ((cap + RT - 1) / RT), (unsigned) n_q), dim3(RT), 0, (cudaStream_t) stream,
               m, ids, steps, (int) cap, (int) s.page_size);
    check("resolve");
    launch_pdl(copy_kernel, dim3(96), dim3(128), 0, (cudaStream_t) stream, m, runs_of(slots, host, fmt, s));
    check("copy");
}

void kv_stream_resolve_seg(const QsaSegTable& t, const int32_t* ids, const int32_t* steps, int64_t cap,
                           const QsaShapes& s, void* stream) {
    static_assert(kKvStreamMinSlots == RT, "a streamed slot's pool holds at least one sweep step");
    if (t.n_seg <= 0) return;
    if (s.n_head_kv * s.page_size * (s.head_dim / KV_Q8_GROUP) * 2 % 16 != 0) {
        basalt::log::error("basalt", "kv_stream: a block's scale run must be a multiple of 16 bytes");
        std::exit(1);
    }
    // the slots' pool sizes live in the device table: the caller holds every streamed slot to kKvStreamMinSlots
    launch_pdl(resolve_seg_kernel, dim3((unsigned) ((cap + RT - 1) / RT), (unsigned) t.n_seg), dim3(RT), 0,
               (cudaStream_t) stream, t, ids, steps, (int) cap, (int) s.page_size, ram_admission::geometry(s)?ram_admission::cut():0);
    check("resolve seg");
    launch_pdl(copy_seg_kernel, dim3(96, (unsigned) t.n_seg), dim3(128), 0, (cudaStream_t) stream, t, s);
    check("copy seg");
}

void kv_ring_table(int32_t* page_table, int64_t n_blocks, int64_t n_slots, void* stream) {
    ring_kernel<<<64, 256, 0, (cudaStream_t) stream>>>(page_table, n_blocks, n_slots);
    check("ring table");
}

void kv_ring_restore(const QsaAttnPools& slots, const KvHostPools& host, int fmt, int64_t b0, int64_t b1,
                     int64_t n_slots, const QsaShapes& s, void* stream) {
    const Runs r = runs_of(slots, host, fmt, s);
    for (int64_t b = b0; b < b1;) {
        const int64_t sl = b % n_slots, run = std::min<int64_t>(b1 - b, n_slots - sl);   // up to the ring's end
        for (int a = 0; a < r.n; ++a)
            if (cudaMemcpyAsync(r.dst[a] + sl * r.len[a], r.src[a] + b * r.len[a], (size_t) (run * r.len[a]),
                                cudaMemcpyDefault, (cudaStream_t) stream) != cudaSuccess)
                check("ring restore");
        b += run;
    }
}

namespace {

cudaError_t copy_blocks_to_host(const Runs& r, int64_t host_b0, int64_t dev_b0, int64_t n_blocks, cudaStream_t stream) {
    for (int a = 0; a < r.n; ++a) {
        const cudaError_t e = cudaMemcpyAsync((void*) (r.src[a] + (size_t) host_b0 * (size_t) r.len[a]),
                                              r.dst[a] + (size_t) dev_b0 * (size_t) r.len[a],
                                              (size_t) n_blocks * (size_t) r.len[a], cudaMemcpyDefault, stream);
        if (e != cudaSuccess) return e;
    }
    return cudaSuccess;
}

}  // namespace

void kv_ring_save(const QsaAttnPools& slots, const KvHostPools& host, int fmt, int64_t b0, int64_t b1, int64_t n_slots,
                  const QsaShapes& s, void* stream) {
    const Runs r = runs_of(slots, host, fmt, s);   // src: the host copy, dst: the ring
    for (int64_t b = b0; b < b1;) {
        const int64_t sl = b % n_slots, run = std::min<int64_t>(b1 - b, n_slots - sl);   // up to the ring's end
        if (copy_blocks_to_host(r, b, sl, run, (cudaStream_t) stream) != cudaSuccess) check("ring save");
        b += run;
    }
}

bool kv_stage_from_host(const QsaAttnPools& stage, const KvHostPools& host, int fmt, int64_t n_blocks,
                        const QsaShapes& s, void* stream) {
    if (host.ring_blocks > 0) {
        basalt::log::error("basalt", "kv_stream: stage from host requires linear host pools (ring_blocks=%lld)",
                           (long long) host.ring_blocks);
        return false;
    }
    if (n_blocks <= 0) return true;
    const Runs r = runs_of(stage, host, fmt, s);
    for (int a = 0; a < r.n; ++a) {
        const cudaError_t e = cudaMemcpyAsync(r.dst[a], r.src[a], (size_t) (n_blocks * r.len[a]), cudaMemcpyDefault,
                                              (cudaStream_t) stream);
        if (e != cudaSuccess) {
            (void) cudaGetLastError();
            basalt::log::error("basalt", "kv_stream: stage from host: %s", cudaGetErrorString(e));
            return false;
        }
    }
    return true;
}

bool kv_save_to_host(const QsaAttnPools& stage, const KvHostPools& host, int fmt, int64_t b0, int64_t b1,
                     const QsaShapes& s, void* stream) {
    if (host.ring_blocks > 0) {
        basalt::log::error("basalt", "kv_stream: save to host requires linear host pools (ring_blocks=%lld)",
                           (long long) host.ring_blocks);
        return false;
    }
    if (b1 <= b0) return true;
    const Runs r = runs_of(stage, host, fmt, s);   // r.src: host copy, r.dst: staging pool
    const cudaError_t e = copy_blocks_to_host(r, b0, b0, b1 - b0, (cudaStream_t) stream);
    if (e != cudaSuccess) {
        (void) cudaGetLastError();
        basalt::log::error("basalt", "kv_stream: save to host: %s", cudaGetErrorString(e));
        return false;
    }
    return true;
}

namespace {

struct ResidentRuns {
    const uint8_t* src[4];
    const int32_t* page_table;
};

__device__ void mark_selected_history_stage(const int32_t* __restrict__ ids, const int32_t* __restrict__ steps,
                                            int64_t rows, int64_t cap, int64_t past, int cells_per_page,
                                            unsigned* __restrict__ mask, int64_t col, int lane, int64_t row0,
                                            int64_t row_step) {
    for (int64_t row = row0; row < rows; row += row_step) {
        const int width = steps[(size_t) row * kStepCount + kStepWidth];
        const int cell = (col < width && col < cap) ? ids[(size_t) row * cap + col] : -1;
        const int page = (cell >= 0 && cell < past) ? cell / cells_per_page : -1;
        const int previous = __shfl_up_sync(0xffffffffu, page, 1);
        if (page >= 0 && (lane == 0 || page != previous))
            atomicOr(mask + (page >> 5), 1u << (page & 31));
    }
}

__global__ void mark_selected_history(const int32_t* __restrict__ ids, const int32_t* __restrict__ steps, int64_t rows,
                                      int64_t cap, int64_t past, int cells_per_page, unsigned* __restrict__ mask) {
    const int64_t col = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int lane = (int) (threadIdx.x & 31);
    mark_selected_history_stage(ids, steps, rows, cap, past, cells_per_page, mask, col, lane, blockIdx.y, gridDim.y);
}

__device__ void copy_selected_history_stage(const Runs& planes, const ResidentRuns& res,
                                            const uint32_t* __restrict__ mask, int pages, int cells_per_page,
                                            int kv_heads, int partial, int page, int lane) {
    if (page >= pages || !(mask[page >> 5] & (1u << (page & 31)))) return;
    const int sl = res.page_table != nullptr ? res.page_table[page] : -1;
    const bool from_res = sl >= 0;
    const size_t src_idx = from_res ? (size_t) sl : (size_t) page;
    const bool is_partial = (page + 1 == pages && partial != 0);
    if (!is_partial && planes.n == 4 && planes.len[0] == 2048 && planes.len[1] == 2048 && planes.len[2] == 64 &&
        planes.len[3] == 64) {
        // Standard INT8 page: copy all 4 planes with 4x ILP, pulling resident pages D2D and evicted pages via __ldcv.
        const uint4* ks = reinterpret_cast<const uint4*>((from_res ? res.src[0] : planes.src[0]) + src_idx * 2048u);
        const uint4* vs = reinterpret_cast<const uint4*>((from_res ? res.src[1] : planes.src[1]) + src_idx * 2048u);
        const uint4* kss = reinterpret_cast<const uint4*>((from_res ? res.src[2] : planes.src[2]) + src_idx * 64u);
        const uint4* vss = reinterpret_cast<const uint4*>((from_res ? res.src[3] : planes.src[3]) + src_idx * 64u);
        uint4* kd = reinterpret_cast<uint4*>(planes.dst[0] + (size_t) page * 2048u);
        uint4* vd = reinterpret_cast<uint4*>(planes.dst[1] + (size_t) page * 2048u);
        uint4* ksd = reinterpret_cast<uint4*>(planes.dst[2] + (size_t) page * 64u);
        uint4* vsd = reinterpret_cast<uint4*>(planes.dst[3] + (size_t) page * 64u);
        uint4 kv[4], vv[4], sv{};
        if (from_res) {
#pragma unroll
            for (int u = 0; u < 4; ++u) kv[u] = ks[lane + u * 32];
#pragma unroll
            for (int u = 0; u < 4; ++u) vv[u] = vs[lane + u * 32];
            if (lane < 4) sv = kss[lane];
            else if (lane < 8) sv = vss[lane - 4];
        } else {
#pragma unroll
            for (int u = 0; u < 4; ++u) kv[u] = __ldcv(ks + lane + u * 32);
#pragma unroll
            for (int u = 0; u < 4; ++u) vv[u] = __ldcv(vs + lane + u * 32);
            if (lane < 4) sv = __ldcv(kss + lane);
            else if (lane < 8) sv = __ldcv(vss + lane - 4);
        }
#pragma unroll
        for (int u = 0; u < 4; ++u) kd[lane + u * 32] = kv[u];
#pragma unroll
        for (int u = 0; u < 4; ++u) vd[lane + u * 32] = vv[u];
        if (lane < 4) ksd[lane] = sv;
        else if (lane < 8) vsd[lane - 4] = sv;
        return;
    }
    if (!is_partial && planes.n == 2 && planes.len[0] == 1152 && planes.len[1] == 1152) {
        // Standard packed 4-bit page: overlap both K and V loads.
        const uint4* ks = reinterpret_cast<const uint4*>((from_res ? res.src[0] : planes.src[0]) + src_idx * 1152u);
        const uint4* vs = reinterpret_cast<const uint4*>((from_res ? res.src[1] : planes.src[1]) + src_idx * 1152u);
        uint4* kd = reinterpret_cast<uint4*>(planes.dst[0] + (size_t) page * 1152u);
        uint4* vd = reinterpret_cast<uint4*>(planes.dst[1] + (size_t) page * 1152u);
        uint4 k0, k1, k2{}, v0, v1, v2{};
        if (from_res) {
            k0 = ks[lane]; k1 = ks[lane + 32];
            v0 = vs[lane]; v1 = vs[lane + 32];
            if (lane < 8) { k2 = ks[lane + 64]; v2 = vs[lane + 64]; }
        } else {
            k0 = __ldcv(ks + lane); k1 = __ldcv(ks + lane + 32);
            v0 = __ldcv(vs + lane); v1 = __ldcv(vs + lane + 32);
            if (lane < 8) { k2 = __ldcv(ks + lane + 64); v2 = __ldcv(vs + lane + 64); }
        }
        kd[lane] = k0; kd[lane + 32] = k1;
        vd[lane] = v0; vd[lane + 32] = v1;
        if (lane < 8) { kd[lane + 64] = k2; vd[lane + 64] = v2; }
        return;
    }
    for (int plane = 0; plane < planes.n; ++plane) {
        const int bytes = planes.len[plane];
        const uint8_t* src = (from_res ? res.src[plane] : planes.src[plane]) + src_idx * (size_t) bytes;
        uint8_t* dst = planes.dst[plane] + (size_t) page * (size_t) bytes;
        if (is_partial) {
            // The final old page can share cells with the just-appended chunk. Each KV head has its own cell axis.
            const int cell_bytes = bytes / (kv_heads * cells_per_page);
            for (int i = lane; i < bytes / 4; i += 32)
                if (((i * 4) / cell_bytes) % cells_per_page < partial)
                    reinterpret_cast<uint32_t*>(dst)[i] =
                        from_res ? reinterpret_cast<const uint32_t*>(src)[i]
                                 : __ldcv(reinterpret_cast<const uint32_t*>(src) + i);
        } else {
            const uint4* s4 = reinterpret_cast<const uint4*>(src);
            uint4* d4 = reinterpret_cast<uint4*>(dst);
            const int n4 = bytes >> 4;
            const int n4_vec = n4 & ~127;
            int i = lane;
            for (; i < n4_vec; i += 128) {
                uint4 v0, v1, v2, v3;
                if (from_res) {
                    v0 = s4[i]; v1 = s4[i + 32]; v2 = s4[i + 64]; v3 = s4[i + 96];
                } else {
                    v0 = __ldcv(s4 + i); v1 = __ldcv(s4 + i + 32);
                    v2 = __ldcv(s4 + i + 64); v3 = __ldcv(s4 + i + 96);
                }
                d4[i] = v0; d4[i + 32] = v1; d4[i + 64] = v2; d4[i + 96] = v3;
            }
            for (; i < n4; i += 32)
                d4[i] = from_res ? s4[i] : __ldcv(s4 + i);
        }
    }
}

__global__ void copy_selected_history(Runs planes, ResidentRuns res, const uint32_t* __restrict__ mask, int pages,
                                      int cells_per_page, int kv_heads, int partial) {
    const int lane = (int) (threadIdx.x & 31);
    const int page = (int) (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32);
    copy_selected_history_stage(planes, res, mask, pages, cells_per_page, kv_heads, partial, page, lane);
}

// The marked pages that a resident slot holds: copied device to device and unmarked, one warp a page.
__global__ void take_resident_pages(Runs planes, ResidentRuns res, uint32_t* __restrict__ mask, int pages,
                                    int cells_per_page, int kv_heads) {
    const int lane = (int) (threadIdx.x & 31);
    const int page = (int) (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32);
    if (page >= pages || res.page_table[page] < 0) return;
    copy_selected_history_stage(planes, res, mask, pages, cells_per_page, kv_heads, 0, page, lane);
    __syncwarp();   // every lane has read the mask
    if (lane == 0) atomicAnd(mask + (page >> 5), ~(1u << (page & 31)));
}

// Clears `mask` and marks the pages of [0, past) that the selections name.
cudaError_t mark_selected_pages(const int32_t* ids, const int32_t* steps, int64_t rows, int64_t cap, int64_t past,
                                int page_size, uint32_t* mask, cudaStream_t cs) {
    const int64_t pages = (past + page_size - 1) / page_size;
    if (const cudaError_t e = cudaMemsetAsync(mask, 0, (size_t) ((pages + 31) / 32) * sizeof(*mask), cs); e != cudaSuccess)
        return e;
    const unsigned gy = (unsigned) std::min<int64_t>(rows, 65535);
    mark_selected_history<<<dim3((unsigned) ((cap + 255) / 256), gy), 256, 0, cs>>>(ids, steps, rows, cap, past,
                                                                                    page_size, mask);
    return cudaPeekAtLastError();
}

}  // namespace

bool kv_stage_selected_ready(int fmt, const QsaShapes& s) {
    if (fmt != kKvF16 && fmt != kKvInt8 && fmt != kKvQ4 && fmt != kKvK8V5) return false;
    if (s.page_size <= 0 || s.n_head_kv <= 0 || s.head_dim <= 0) return false;
    if (fmt == kKvInt8 && (s.head_dim % KV_Q8_GROUP) != 0) return false;
    if (fmt == kKvQ4 && (s.head_dim % QK4_0) != 0) return false;
    if (fmt == kKvK8V5 && (s.head_dim % K8V5_BLOCK) != 0) return false;
    const Runs planes = runs_of(QsaAttnPools{}, KvHostPools{}, fmt, s);
    const int64_t rows_per_page = s.n_head_kv * s.page_size;
    for (int a = 0; a < planes.n; ++a)
        if (planes.len[a] <= 0 || (planes.len[a] % 16) != 0 || (planes.len[a] % rows_per_page) != 0 ||
            ((planes.len[a] / rows_per_page) % 4) != 0)
            return false;
    return planes.n > 0;
}

bool kv_stage_selected(const QsaAttnPools& stage, const KvHostPools& host, int fmt, const QsaShapes& s,
                       int64_t past, int64_t rows, int64_t cap, const int32_t* ids, const int32_t* steps,
                       uint32_t* page_mask, void* stream, const QsaAttnPools* resident) {
    if (host.ring_blocks > 0) {
        basalt::log::error("basalt", "kv_stream: kv_stage_selected requires linear host pools (ring_blocks=%lld)",
                           (long long) host.ring_blocks);
        return false;
    }
    if (!kv_stage_selected_ready(fmt, s)) {
        basalt::log::error("basalt", "kv_stream: kv_stage_selected geometry/format %d is unsupported", fmt);
        return false;
    }
    if (past <= 0 || rows <= 0 || cap <= 0) return true;
    if (ids == nullptr || steps == nullptr || page_mask == nullptr ||
        (((uintptr_t) ids | (uintptr_t) steps | (uintptr_t) page_mask) & 3u) != 0) {
        basalt::log::error("basalt", "kv_stream: kv_stage_selected ids/steps/page_mask pointers are null or misaligned");
        return false;
    }
    const Runs planes = runs_of(stage, host, fmt, s);
    for (int a = 0; a < planes.n; ++a) {
        if (planes.src[a] == nullptr || planes.dst[a] == nullptr ||
            (((uintptr_t) planes.src[a] | (uintptr_t) planes.dst[a]) & 15u) != 0) {
            basalt::log::error("basalt", "kv_stream: kv_stage_selected plane %d pointers are null or misaligned", a);
            return false;
        }
    }
    const int pages = (int) ((past + s.page_size - 1) / s.page_size);
    const auto cs = (cudaStream_t) stream;
    if (const cudaError_t e = mark_selected_pages(ids, steps, rows, cap, past, (int) s.page_size, page_mask, cs);
        e != cudaSuccess) {
        (void) cudaGetLastError();
        basalt::log::error("basalt", "kv_stream: marking selected history pages: %s", cudaGetErrorString(e));
        return false;
    }
    ResidentRuns res{};
    if (resident != nullptr && resident->page_table != nullptr && (((uintptr_t) resident->page_table) & 3u) == 0) {
        const Runs rr = runs_of(*resident, host, fmt, s);
        bool ok = rr.n == planes.n;
        for (int a = 0; ok && a < rr.n; ++a)
            ok = rr.dst[a] != nullptr && (((uintptr_t) rr.dst[a]) & 15u) == 0;
        if (ok) {
            for (int a = 0; a < rr.n; ++a) res.src[a] = rr.dst[a];
            res.page_table = resident->page_table;
        }
    }
    copy_selected_history<<<(unsigned) ((pages + 7) / 8), 256, 0, cs>>>(
        planes, res, page_mask, pages, (int) s.page_size, (int) s.n_head_kv, (int) (past % s.page_size));
    if (const cudaError_t e = cudaPeekAtLastError(); e != cudaSuccess) {
        (void) cudaGetLastError();
        basalt::log::error("basalt", "kv_stream: staging selected history pages: %s", cudaGetErrorString(e));
        return false;
    }
    return true;
}

KvStreamCounters kv_stream_counters(const KvStreamMap& m) {
    int32_t c[kKvCtlInts] = {};
    KvStreamCounters r;
    if (m.ctl == nullptr || basalt::core::device_copy(c, m.ctl, sizeof(c), cudaMemcpyDeviceToHost) != cudaSuccess) return r;
    const unsigned long long* u = reinterpret_cast<const unsigned long long*>(c + 4);
    r.misses = u[0];
    r.lookups = u[1];
    r.calls = u[2];
    r.overflow = c[3] != 0;
    return r;
}

namespace {

__device__ __forceinline__ unsigned long long disk_gtimer_ns() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

__device__ __forceinline__ void copy_vec16(void* dst, const void* src, int bytes, int lane, int stride) {
    uint4* d = reinterpret_cast<uint4*>(dst);
    const uint4* s = reinterpret_cast<const uint4*>(src);
    const int n = bytes >> 4;
    for (int i = lane; i < n; i += stride) d[i] = s[i];
}

__device__ void disk_prepare_part(const KvStreamMap& m, const KvDiskDev& d, int layer) {
    __shared__ int s_placed, s_overflow, s_disk_n, s_ring_n, s_invalid, s_already_failed;
    __shared__ int64_t s_flushed;
    if (threadIdx.x == 0) {
        s_placed = m.ctl[2];
        s_overflow = m.ctl[3];
    }
    __syncthreads();

    if (s_placed == 0 && s_overflow == 0) {
        if (threadIdx.x == 0) {
            d.dev_ctl->active_seq = 0;
            d.dev_ctl->ring_count = 0;
            d.dev_ctl->miss_count = 0;
            d.dev_ctl->prep_failed = 0;
            d.dev_ctl->wait_failed = 0;
        }
        return;
    }

    if (threadIdx.x == 0) {
        s_already_failed = d.doorbell->failed != 0 ? 1 : 0;
        s_flushed = d.flushed_blocks != nullptr ? *d.flushed_blocks : 0;
        s_disk_n = 0;
        s_ring_n = 0;
        s_invalid = 0;
    }
    __syncthreads();

    if (s_already_failed != 0) {
        if (threadIdx.x == 0) {
            d.dev_ctl->active_seq = 0;
            d.dev_ctl->ring_count = 0;
            d.dev_ctl->miss_count = 0;
            d.dev_ctl->prep_failed = 1;
            d.dev_ctl->wait_failed = 0;
        }
        return;
    }

    if (s_overflow != 0 || s_placed < 0 || s_placed > d.staging_blocks) {
        if (threadIdx.x == 0) {
            d.doorbell->active_seq = 0;
            d.doorbell->miss_count = 0;
            d.doorbell->failed = 1;
            __threadfence_system();
            d.dev_ctl->active_seq = 0;
            d.dev_ctl->ring_count = 0;
            d.dev_ctl->miss_count = 0;
            d.dev_ctl->prep_failed = 1;
            d.dev_ctl->wait_failed = 0;
        }
        return;
    }

    for (int i = (int) threadIdx.x; i < s_placed; i += (int) blockDim.x) {
        const int32_t blk = m.miss_block[i];
        const int32_t slot = m.miss_slot[i];
        if (blk < 0 || blk >= d.max_blocks || slot < 0) {
            atomicExch(&s_invalid, 1);
            continue;
        }
        if ((int64_t) blk < s_flushed) {
            const int idx = atomicAdd(&s_disk_n, 1);
            d.miss_blocks[idx] = blk;
            d.miss_slots[idx] = slot;
        } else {
            const int idx = atomicAdd(&s_ring_n, 1);
            d.ring_blocks[idx] = blk;
            d.ring_slots[idx] = slot;
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        if (s_invalid != 0) {
            d.doorbell->active_seq = 0;
            d.doorbell->miss_count = 0;
            d.doorbell->failed = 1;
            __threadfence_system();
            d.dev_ctl->active_seq = 0;
            d.dev_ctl->ring_count = 0;
            d.dev_ctl->miss_count = 0;
            d.dev_ctl->prep_failed = 1;
            d.dev_ctl->wait_failed = 0;
            return;
        }
        uint64_t active_seq = 0;
        if (s_disk_n > 0) {
            const uint64_t seq = d.doorbell->gpu_seq + 1;
            d.doorbell->gpu_seq = seq;
            d.doorbell->active_seq = seq;
            d.doorbell->layer = (uint32_t) layer;
            d.doorbell->miss_count = (uint32_t) s_disk_n;
            __threadfence_system();
            d.doorbell->req_seq = seq;
            __threadfence_system();
            active_seq = seq;
        }
        d.dev_ctl->active_seq = active_seq;
        d.dev_ctl->ring_count = s_ring_n;
        d.dev_ctl->miss_count = s_disk_n;
        d.dev_ctl->prep_failed = 0;
        d.dev_ctl->wait_failed = 0;
    }
}

__global__ void __launch_bounds__(RT) resolve_disk_kernel(KvStreamMap m, KvDiskDev d, int layer,
                                                          const int32_t* __restrict__ ids,
                                                          const int32_t* __restrict__ steps, int cap, int page_size) {
    pdl_launch_dependents();
    pdl_wait();
    if (!resolve_part(m, ids + (long long) blockIdx.y * cap, steps + (long long) blockIdx.y * kStepCount, 1, cap,
                      page_size, (int) blockIdx.x, (int) gridDim.x, (int) (gridDim.x * gridDim.y)))
        return;
    __syncthreads();
    disk_prepare_part(m, d, layer);
}

// Native NVFP4: one E4M3 scale pair and 16 E2M1 bytes per 32 values.
// Codes form a 1 KiB aligned disk page. Recreate the in-VRAM 18-byte blocks verbatim.
__device__ __forceinline__ void fp4_join(QsaAttnPools dst,int sl,const void* k,const void* v,
                                        const uint16_t* ks,const uint16_t* vs,int t,int nt) {
    for(int i=t;i<64;i+=nt) {
        const int j=i&31;
        uint4 words=static_cast<const uint4*>(i<32?k:v)[j];
        auto* out=reinterpret_cast<uint16_t*>(const_cast<uint8_t*>(i<32?dst.k_q4:dst.v_q4))+(sl*32+j)*9;
        out[0]=(i<32?ks:vs)[j];
        #pragma unroll
        for(int x=0;x<8;x++)out[1+x]=reinterpret_cast<const uint16_t*>(&words)[x];
    }
}
__global__ void disk_ring_wait_kernel(QsaAttnPools slots, KvHostPools host, KvDiskDev d, unsigned long long* abort_word,
                                      unsigned long long timeout_ns) {
    pdl_launch_dependents();
    pdl_wait();
    // Read only immutable prepare fields; wait failures are written to wait_failed for disk_copy_staging_kernel.
    const int prep_failed = d.dev_ctl->prep_failed;
    const int n_ring = (prep_failed == 0) ? d.dev_ctl->ring_count : 0;
    if (n_ring > 0) {
        const int half_scale_elems = d.half_scale_bytes / (int) sizeof(uint16_t);
        for (int idx = (int) blockIdx.x; idx < n_ring; idx += (int) gridDim.x) {
            const int64_t blk = (int64_t) d.ring_blocks[idx];
            const int64_t rblk = host.ring_blocks > 0 ? (blk % host.ring_blocks) : blk;
            const int64_t dslot = (int64_t) d.ring_slots[idx];
            if(d.fmt==kKvQ4) {
                fp4_join(slots,dslot,host.k_q+rblk*512,host.v_q+rblk*512,
                         host.k_scale+rblk*32,host.v_scale+rblk*32,threadIdx.x,blockDim.x);
                continue;
            }
            if (d.fmt == kKvF16) { kv_disk_fp16::ring_copy(slots, host, rblk, dslot, d); continue; }
            copy_vec16(const_cast<int8_t*>(slots.k_q) + dslot * d.half_code_bytes,
                       host.k_q + rblk * d.half_code_bytes, d.half_code_bytes, (int) threadIdx.x, (int) blockDim.x);
            copy_vec16(const_cast<int8_t*>(slots.v_q) + dslot * d.half_code_bytes,
                       host.v_q + rblk * d.half_code_bytes, d.half_code_bytes, (int) threadIdx.x, (int) blockDim.x);
            copy_vec16(const_cast<uint16_t*>(slots.k_scale) + dslot * half_scale_elems,
                       host.k_scale + rblk * half_scale_elems, d.half_scale_bytes, (int) threadIdx.x,
                       (int) blockDim.x);
            copy_vec16(const_cast<uint16_t*>(slots.v_scale) + dslot * half_scale_elems,
                       host.v_scale + rblk * half_scale_elems, d.half_scale_bytes, (int) threadIdx.x,
                       (int) blockDim.x);
        }
        __syncthreads();
    }

    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    if (prep_failed != 0) {
        if (abort_word != nullptr) {
            *abort_word = wait_abort_code_of(kWaitHostRelease, 1, __LINE__, 0);
            __threadfence_system();
        }
        return;
    }
    const uint64_t target = d.dev_ctl->active_seq;
    if (target == 0) return;

    if (d.doorbell->failed != 0) {
        d.dev_ctl->wait_failed = 1;
        if (abort_word != nullptr) {
            *abort_word = wait_abort_code_of(kWaitHostRelease, 1, __LINE__, 0);
            __threadfence_system();
        }
        return;
    }
    const unsigned long long t0 = disk_gtimer_ns();
    while (d.doorbell->done_seq < target) {
        if (d.doorbell->failed != 0) {
            d.dev_ctl->wait_failed = 1;
            if (abort_word != nullptr) {
                *abort_word = wait_abort_code_of(kWaitHostRelease, 1, __LINE__, 0);
                __threadfence_system();
            }
            return;
        }
        const unsigned long long elapsed = disk_gtimer_ns() - t0;
        if (elapsed >= kWaitPollNs &&
            wait_give_up(abort_word, elapsed, timeout_ns, wait_abort_code_of(kWaitHostRelease, 0, __LINE__, 0))) {
            d.doorbell->failed = 1;
            d.dev_ctl->wait_failed = 1;
            __threadfence_system();
            return;
        }
        __nanosleep(1000);
    }
    __threadfence_system();
    if (d.doorbell->failed != 0) {
        d.dev_ctl->wait_failed = 1;
        if (abort_word != nullptr) {
            *abort_word = wait_abort_code_of(kWaitHostRelease, 2, __LINE__, 0);
            __threadfence_system();
        }
    }
}

__global__ void disk_copy_staging_kernel(QsaAttnPools slots, KvDiskDev d) {
    pdl_launch_dependents();
    pdl_wait();
    const KvDiskDevCtl ctl = *d.dev_ctl;
    const int n_disk = (ctl.prep_failed == 0 && ctl.wait_failed == 0) ? ctl.miss_count : 0;
    if (n_disk <= 0) return;
    const int half_scale_elems = d.half_scale_bytes / (int) sizeof(uint16_t);
    for (int idx = (int) blockIdx.x; idx < n_disk; idx += (int) gridDim.x) {
        const int64_t dslot = (int64_t) d.miss_slots[idx];
        const uint8_t* src_codes = d.stage_codes + (int64_t) idx * 2 * (int64_t) d.half_code_bytes;
        if(d.fmt==kKvQ4) {
            const auto* scale=d.stage_scales+idx*64;
            fp4_join(slots,dslot,src_codes,src_codes+512,scale,scale+32,threadIdx.x,blockDim.x);
            continue;
        }
        if (d.fmt == kKvF16) { kv_disk_fp16::staging_to_slot(slots, dslot, src_codes, d); continue; }
        const uint16_t* src_scales = d.stage_scales + (int64_t) idx * 2 * half_scale_elems;
        copy_vec16(const_cast<int8_t*>(slots.k_q) + dslot * d.half_code_bytes, src_codes, d.half_code_bytes,
                   (int) threadIdx.x, (int) blockDim.x);
        copy_vec16(const_cast<int8_t*>(slots.v_q) + dslot * d.half_code_bytes, src_codes + d.half_code_bytes,
                   d.half_code_bytes, (int) threadIdx.x, (int) blockDim.x);
        copy_vec16(const_cast<uint16_t*>(slots.k_scale) + dslot * half_scale_elems, src_scales, d.half_scale_bytes,
                   (int) threadIdx.x, (int) blockDim.x);
        copy_vec16(const_cast<uint16_t*>(slots.v_scale) + dslot * half_scale_elems, src_scales + half_scale_elems,
                   d.half_scale_bytes, (int) threadIdx.x, (int) blockDim.x);
    }
}

__global__ void disk_pack_stage_kernel(QsaAttnPools stage, int64_t stage_off, int64_t count, KvDiskDev d, const int* stop=nullptr) {
    if(stop && *stop)return;
    const int half_scale_elems = d.half_scale_bytes / (int) sizeof(uint16_t);
    for (int64_t idx = (int64_t) blockIdx.x; idx < count; idx += (int64_t) gridDim.x) {
        const int64_t sslot = stage_off + idx;
        uint8_t* dst_codes = d.stage_codes + idx * 2 * (int64_t) d.half_code_bytes;
        if (d.fmt == kKvF16) { kv_disk_fp16::stage_to_packed(stage, sslot, dst_codes, d); continue; }
        uint16_t* dst_scales = d.stage_scales + idx * 2 * half_scale_elems;
        if(d.fmt==kKvQ4) {
            for(int i=threadIdx.x;i<64;i+=blockDim.x) {
                const auto* in=reinterpret_cast<const uint16_t*>(i<32?stage.k_q4:stage.v_q4)+(sslot*32+(i&31))*9;
                dst_scales[i]=in[0];
                uint4 words{};
                #pragma unroll
                for(int j=0;j<8;j++) reinterpret_cast<uint16_t*>(&words)[j]=in[j+1];
                reinterpret_cast<uint4*>(dst_codes)[i]=words;
            }
            continue;
        }
        copy_vec16(dst_codes, stage.k_q + sslot * d.half_code_bytes, d.half_code_bytes, (int) threadIdx.x,
                   (int) blockDim.x);
        copy_vec16(dst_codes + d.half_code_bytes, stage.v_q + sslot * d.half_code_bytes, d.half_code_bytes,
                   (int) threadIdx.x, (int) blockDim.x);
        copy_vec16(dst_scales, stage.k_scale + sslot * half_scale_elems, d.half_scale_bytes, (int) threadIdx.x,
                   (int) blockDim.x);
        copy_vec16(dst_scales + half_scale_elems, stage.v_scale + sslot * half_scale_elems, d.half_scale_bytes,
                   (int) threadIdx.x, (int) blockDim.x);
    }
}

// Block idx of the staging buffers goes to stage block `stage_off + idx`, or to miss_slots[idx] when stage_off < 0.
__global__ void disk_unpack_stage_kernel(QsaAttnPools stage, int64_t stage_off, int64_t count, KvDiskDev d) {
    const int half_scale_elems = d.half_scale_bytes / (int) sizeof(uint16_t);
    for (int64_t idx = (int64_t) blockIdx.x; idx < count; idx += (int64_t) gridDim.x) {
        const int64_t sslot = stage_off < 0 ? (int64_t) d.miss_slots[idx] : stage_off + idx;
        const uint8_t* src_codes = d.stage_codes + idx * 2 * (int64_t) d.half_code_bytes;
        if(d.fmt==kKvQ4){
            const uint16_t* scale=d.stage_scales+idx*64;
            fp4_join(stage,int(sslot),src_codes,src_codes+512,scale,scale+32,threadIdx.x,blockDim.x);
            continue;
        }
        if (d.fmt == kKvF16) { kv_disk_fp16::packed_to_stage(stage, sslot, src_codes, d); continue; }
        const uint16_t* src_scales = d.stage_scales + idx * 2 * half_scale_elems;
        copy_vec16(const_cast<int8_t*>(stage.k_q) + sslot * d.half_code_bytes, src_codes, d.half_code_bytes,
                   (int) threadIdx.x, (int) blockDim.x);
        copy_vec16(const_cast<int8_t*>(stage.v_q) + sslot * d.half_code_bytes, src_codes + d.half_code_bytes,
                   d.half_code_bytes, (int) threadIdx.x, (int) blockDim.x);
        copy_vec16(const_cast<uint16_t*>(stage.k_scale) + sslot * half_scale_elems, src_scales, d.half_scale_bytes,
                   (int) threadIdx.x, (int) blockDim.x);
        copy_vec16(const_cast<uint16_t*>(stage.v_scale) + sslot * half_scale_elems, src_scales + half_scale_elems,
                   d.half_scale_bytes, (int) threadIdx.x, (int) blockDim.x);
    }
}

}  // namespace

// Isolated single-session Qwen4 TP2 SSD adapter. The CUDA stream orders the
// ten QSA layers. Each rank owns its own pool, table directory and file.
namespace {
namespace mf = mflashkv::cuda;
constexpr int Layers=10, Pages=262144, Nstats=30, Budget=32;
constexpr int MaxSel=514*16, MaxCandidates=1024;
struct alignas(16) Network{
    float selected[256][16],fault[256][16],base[8][16],tail[8][16],out[16],bias;
};
struct Views { int* t[Layers]{}; };
// Committed, cold KV pages placed into the prefill object's own temporary
// GPU buffers after all prefill streams have drained. No host KV mirror.
struct Spans {
    uint8_t* data[9];
    int pages[9];
};
struct CacheIndex {
    int active, used, bound[Layers];
    int parked;
    struct Reserve { uint8_t* base; int count; } reserve;
    uint8_t* slots[Layers*Pages];
};
__global__ void map_cold(CacheIndex* idx,const __grid_constant__ Spans span,int* table,int layer,int start,int count) {
    __shared__ int sums[32];
    int used=idx->used;
    for(int k0=0;k0<count;k0+=blockDim.x) { int j=k0+threadIdx.x;
        int b=start+j;
        bool wanted=j<count && table[b]<0;
        int total;
        int off=used+block_scan(int(wanted),sums,total);
        if(wanted){
            for(int k=0;k<9;k++){
                if(off<span.pages[k]){
                    idx->slots[layer*Pages+b]=span.data[k]+size_t(off)*1024;
                    break;
                }
                off-=span.pages[k];
            }
        }
        used+=total;
        __syncthreads();
    }
    if(!threadIdx.x)idx->used=used;
}
__global__ void fill_cold(CacheIndex* idx,const uint8_t* src,int layer,int start,int count) {
    for(int b=(blockIdx.x*blockDim.x+threadIdx.x)/32;b<count;b+=blockDim.x*gridDim.x/32) {
        uint8_t* dst=idx->slots[layer*Pages+start+b];
        if(dst) copy_vec16(dst,src+size_t(b)*1024,1024,threadIdx.x%32,32);
    }
}
#include "page_depot.cuh"
struct alignas(16) PageBatch {
    TpCandidates early;
    int ahead_count, ahead_ids[8];
    PageDepot* depot;
    CacheIndex* idx;
    int victim[MaxSel];
    int read_index[MaxSel], reads, lane_pages;

    uint64_t off[1024];
    int index[MaxSel], pred[2][Budget], np[2], target[2];
    int page_base, slot, pos0, slow;
    const uint8_t* pinned;
    int keep;
    int pos[1025],pos2[1025],ops,expected,cut,pagecut;
    unsigned long long begin;
    alignas(16) uint8_t saved[Budget*1024];
    Network net;
    uint32_t step;
    int qualifying,cur,last,watermark,failed;
    uint2 trace[Pages];

    uint64_t scored[MaxCandidates];
};
__device__ __forceinline__ bool cached(const PageBatch* q,int layer,int b){
    return b<q->keep || (q->idx && q->idx->active && q->idx->slots[layer*Pages+b]);
}
// Graph rows for a tensor rank run in stream order. Separate disk
// watermarks, page tables, scale banks and LRU state per conversation.
// Only the transport is shared, and only with no speculative read in flight.
void mf_ok(cudaError_t,const char*);
#include "page_depot.inc"
struct RankTransport {
    DepotOwner cache;
    GpuRing read{}, write{}, aux[2]{};
    int lanes = 1;
    ~RankTransport(){
        for (auto& l : aux) if (l.owner) gpu_ring_destroy(l);
        if(write.owner)gpu_ring_destroy(write);
        if(read.owner)gpu_ring_destroy(read);
    }
};
struct Pool {
    std::shared_ptr<RankTransport> io;
    const void *door{};
    KvDiskBacking* backing{};
    int device{}, disk_slot{}, blocks{};
    PolicyState* policy{};
    int prefix{};
    mf::PureLRU *lru{};
    bool *miss{};
    int *evicted{};
    Views views;
    int* ctl[Layers]{};
    GpuRing ring{}, odd{}, writer{}, lane2{}; int guide{},split_at{};
    uint16_t *scale[Layers][2]{},*mapped[Layers][2]{};
    uint8_t *hbuf[Layers]{},*mirror[Layers]{};
    CacheIndex* idx{};
    uint8_t* overflow{};
    const void* borrower{};
    PageBatch* q{};
    int budget{},warm{};
    float threshold{};
};
struct MfState {
    mf::PureLRU *lru{};
    bool *miss{};
    unsigned long long *counts{};
    int rank{}, layer{};
    Pool* pool{};
};
std::mutex mf_lock;
std::map<const int32_t*,MfState> mf_maps;
std::map<const void*,Pool> v2_pools;
void mf_ok(cudaError_t e,const char* op) {
    if (e==cudaSuccess) return;
    std::fprintf(stderr,"MFlashKV %s: %s\n",op,cudaGetErrorString(e));
    std::exit(2);
}
MfState mf_find(const KvStreamMap& m) {
    std::lock_guard<std::mutex> lk(mf_lock);
    return mf_maps.at(m.ctl);
}
// One stable, distinct list for all selected pages. The transient -2 is
// internal to this ordered operation, and never passed to attention.
__device__ __forceinline__ void mf_collect_part(KvStreamMap m,const int32_t* ids,
            const int32_t* steps,int rows,int cap,int page,int limit,int layer,PageBatch* batch,KvDiskDev disk,
            QsaSegTable seg,int slot) {
    __shared__ int sums[32];
    if(slot>=0) {
        rows=0;
        for(int j=0;j<seg.n_seg;++j) {
            const QsaSeg a=seg.segs[j];
            if(a.slot!=slot || a.len<=0) continue;
            if(a.first<0 || a.len>16 || a.first>seg.n_rows-a.len) {
                if(!threadIdx.x)m.ctl[3]=1;
                break;
            }
            ids+=int64_t(a.first)*cap;
            steps+=int64_t(a.first)*kStepCount;
            rows=a.len;
            break;
        }
    }
    if(!threadIdx.x && batch) {
        batch->pos0=rows>0?steps[kStepPos]:-1;
        batch->watermark=int(*disk.flushed_blocks);
        batch->failed=int(disk.doorbell->failed);
    }
    int n=0;
    for(int q=0;q<rows;++q) {
        int width=steps[q*kStepCount+kStepWidth];
        if(width<0 || width>cap) { if(threadIdx.x==0) m.ctl[3]=1; width=0; }
        const int* row=ids+int64_t(q)*cap;
        for(int off=0;off<width;off+=RT){
            int j=off+threadIdx.x;
            int b=j<width ? row[j]/page : -1;
            bool fresh=j<width && (!j || row[j-1]/page!=b);
            if(fresh && (row[j]<0 || b>=m.n_blocks)) {atomicExch(m.ctl+3,1); fresh=false;}
            int old=-1;
            if(fresh) { old=atomicExch(m.page_table+b,-2); fresh=old!=-2; }
            int count;
            const int idx=block_scan(int(fresh),sums,count);
            if(fresh && n+idx<limit) {
                m.slot_stamp[n+idx]=layer*int(m.n_blocks)+b;
                m.slot_block[n+idx]=old;
            }
            n+=count;
        }
    }
    if(threadIdx.x==0) {
        m.ctl[2]=0;
        if(n>limit) m.ctl[3]=1;
        m.ctl[10]=min(n,limit);
    }
}
__global__ void __launch_bounds__(RT) mf_collect(KvStreamMap m,const int32_t* ids,
            const int32_t* steps,int rows,int cap,int page,int limit,int layer,PageBatch* batch,KvDiskDev disk,
            QsaSegTable seg,int slot) {
    mf_collect_part(m,ids,steps,rows,cap,page,limit,layer,batch,disk,seg,slot);
}
__device__ __forceinline__ void mf_publish_part(KvStreamMap m,const Views& views,int layer,PageBatch* q,
    const bool* miss,const int* evicted,unsigned long long* counters,bool warm,const int* steps,bool single,bool score) {
    int n=m.ctl[10];
    if(single && n>MaxSel){ if(!threadIdx.x)m.ctl[3]=1;return; }
    if(single){
        if(!threadIdx.x){
            if(layer==0 && q->pos0>=0){
                int pos=q->pos0;
                q->step+=(q->step && q->last+1==pos)?1u:16u;
                q->last=pos;q->cur=pos/4;
            }
            q->qualifying=0;
        }
        __syncthreads();
    }
    for(int i=threadIdx.x;i<n;i+=RT){
        int b=m.slot_stamp[i]-layer*int(m.n_blocks), sl=m.slot_ref[i];
        if(sl<0 || sl>=m.n_slots*Layers){atomicExch(m.ctl+3,1);continue;}
        int old=evicted[i];
        if(single)q->victim[i]=-1;
        if(old>=0){
            int k=old/int(m.n_blocks),page=old%int(m.n_blocks);
            if(k>=Layers || views.t[k]==nullptr){atomicExch(m.ctl+3,1);continue;}
            // Only migrate an old, still-valid and completely committed page.
            // The LRU can retain stale slot metadata after a logical reset.
            if(single && q->idx && q->idx->active && views.t[k][page]==sl &&
               page<q->idx->bound[k] && !q->idx->slots[k*Pages+page])q->victim[i]=k*Pages+page;
            if(single && q->depot && q->depot->count && views.t[k][page]==sl && page<q->pos0/4 && page<q->watermark)
                q->victim[i]=k*Pages+page;
            views.t[k][page]=-1;
            if(k!=layer) atomicAdd(counters+7,1ULL);
        }
        bool fault=miss[i] || m.slot_block[i]!=sl;
        if(single){
            if(score){
                uint2 cur=q->trace[b];
                q->trace[b]=make_uint2(q->step,(cur.x==q->step?cur.y:0u)|(1u<<layer)|(unsigned(fault)<<(layer+16)));
            }
            if(layer>=2 && fault && b<=q->cur-256)atomicAdd(counters+17,1ULL);
        }
        if(fault) {
            int x=atomicAdd(m.ctl+2,1);
            m.miss_block[x]=b; m.miss_slot[x]=sl;
        }
        m.page_table[b]=sl;
    }
    __syncthreads();
    if(!threadIdx.x) {
        const int faults=m.ctl[2];
        m.ctl[11]=n;
        auto c=reinterpret_cast<unsigned long long*>(m.ctl+4);
        c[0]+=faults; c[1]+=n; ++c[2];
        ++m.ctl[0]; m.ctl[10]=0;
        auto row=counters+(warm?0:3);
        ++row[0]; row[1]+=n; row[2]+=faults;
        if(m.ctl[3]) ++counters[6];
    }
}
__global__ void __launch_bounds__(RT) mf_publish(KvStreamMap m,const __grid_constant__ Views views,int layer,PageBatch* q,
    const bool* miss,const int* evicted,unsigned long long* counters,bool warm,const int* steps,bool single,bool score) {
    mf_publish_part(m,views,layer,q,miss,evicted,counters,warm,steps,single,score);
}
__global__ void __launch_bounds__(RT) mf_issue(KvStreamMap m,KvDiskDev disk,int layer) {
    disk_prepare_part(m,disk,layer);
}
__global__ void mf_warm_copy(KvStreamMap m,const __grid_constant__ Runs runs){
    copy_misses(m,runs,blockIdx.x,gridDim.x);
}
// No speculative insertion into the LRU. The outstanding batch is staging
// space only. Consume and place exact page matches before reusing the ring.
using Counter=unsigned long long;
__device__ void v2_fail(KvDiskDev d,Counter* abort_word,Counter* stats) {
    if(threadIdx.x) return;
    d.doorbell->failed=1;
    if(abort_word)*abort_word=wait_abort_code_of(kWaitHostRelease,1,__LINE__,0);
    ++stats[14];
    __threadfence_system();
}
__device__ __forceinline__ void v2_move(QsaAttnPools dst,int sl,const void* k,const void* v,
        const uint16_t* ks,const uint16_t* vs,int t,int nt) {
    fp4_join(dst,sl,k,v,ks,vs,t,nt);
}
// Exact host mirror for a fixed, explicitly selected subset of QSA layers.
// Empty or rewound pages never bypass flushed_blocks. The SSD remains complete.
__global__ void hot_stage(QsaAttnPools dst,int n,const uint8_t* data,
                          const uint16_t* ks,const uint16_t* vs) {
    for(int b=blockIdx.x;b<n;b+=gridDim.x) {
        auto* pair=data+b*1024;
        v2_move(dst,b,pair,pair+512,ks+b*32,vs+b*32,threadIdx.x,blockDim.x);
    }
}
__global__ void hot_decode(KvStreamMap m,KvDiskDev d,QsaAttnPools slots,KvHostPools h,PageBatch* q,
                    const uint8_t* data,const uint16_t* ks,const uint16_t* vs,
                    Counter* stats,Counter* abort_word) {
    if(m.ctl[3] || q->failed){
        if(!blockIdx.x)v2_fail(d,abort_word,stats);
        return;
    }
    const int flushed=q->watermark;
    for(int i=blockIdx.x;i<m.ctl[2];i+=gridDim.x) {
        int b=m.miss_block[i],sl=m.miss_slot[i];
        if(b>=flushed) {
            int a=h.ring_blocks>0?b%h.ring_blocks:b;
            v2_move(slots,sl,h.k_q+a*512,h.v_q+a*512,h.k_scale+a*32,h.v_scale+a*32,threadIdx.x,blockDim.x);
            if(!threadIdx.x)atomicAdd(stats+13,1ULL);
        } else {
            auto* pair=data+b*1024;
            v2_move(slots,sl,pair,pair+512,ks+b*32,vs+b*32,threadIdx.x,blockDim.x);
            if(!threadIdx.x)atomicAdd(stats+19,1ULL);
        }
    }
}

// Decode only. The page table is the authoritative payload-validity map.
// Start storage as soon as compaction finishes, before the LRU scan.
// On a reset stale directory entries are slots to refill, never cache hits.
__global__ void __launch_bounds__(RT) v4_start(KvStreamMap m,KvDiskDev d,GpuRing r,GpuRing alt,int split_at,PageBatch* q,
                          int layer,Counter* stats,Counter* abort_word) {
    __shared__ int sums[32],flushed;
    __shared__ int read[RT],want[Budget];
    int t=threadIdx.x, n=m.ctl[10];
    if(__syncthreads_or(n<0||n>MaxSel||m.ctl[3]||q->failed||*r.error||(alt.data && *alt.error)||
                        q->watermark<0||q->watermark>m.n_blocks)){
        v2_fail(d,abort_word,stats);return;
    }
    if(!t)q->slow=n>RT;
    if(!n && !q->np[layer&1]) {
        if(!t)q->ops=q->expected=0;
        return;
    }
    if(n>RT){
        // Run bounded waves. The mapped staging buffer is private to this
        // session and idle until the verification window has retired.
        if(__syncthreads_or(d.staging_blocks<n)) {v2_fail(d,abort_word,stats);return;}
        if(q->np[layer&1] && gpu_ring_finish(r)) {v2_fail(d,abort_word,stats);return;}
        if(!t){q->np[layer&1]=0;q->ops=q->expected=0;q->pagecut=0;++stats[20];}
        __syncthreads();
        for(int start=0;start<n;start+=RT) {
            const int j=start+t;
            const bool miss=j<n && m.slot_block[j]<0;
            const int b=miss?m.slot_stamp[j]-layer*int(m.n_blocks):0;
            const int frame=miss && b<q->watermark ? depot_pin(q->depot,m.slot_block[j],depot_key(q->page_base,layer,b)):-1;
            const bool direct=frame<0 && miss && b<q->watermark && in_prompt(q->depot,q->slot,layer,b,m.ctl);
            const bool local=direct || frame>=0 || (miss && b<q->watermark && cached(q,layer,b));
            const bool io=miss && b<q->watermark && !local;
            int pages=0, misses=0, reuse=0;
            const int k=block_scan(int(io),sums,pages);
            block_scan(int(miss),sums,misses);
            block_scan(int(local),sums,reuse);
            if(io)q->off[k]=uint64_t(layer*(r.capacity/10240)+q->page_base+b)*1024;
            if(j<n)q->index[j]=!miss?-2:direct?PromptHit:frame>=0?-DepotIndex-frame:local?-128:io?start+k:-1;
            __syncthreads();
            if(pages){
                if(gpu_ring_issue(r,q->off,pages) || gpu_ring_finish(r)) {v2_fail(d,abort_word,stats);return;}
                for(int x=t;x<pages*64;x+=RT)
                    reinterpret_cast<uint4*>(d.stage_codes+size_t(start)*1024)[x]=reinterpret_cast<const uint4*>(r.data)[x];
            }
            if(!t){
                q->expected+=misses;
                stats[8]+=pages;stats[23]+=reuse;stats[13]+=misses-pages-reuse;stats[15]+=pages;
            }
            __syncthreads();
        }
        return;
    }
    if(t<Budget)want[t]=0;
    if(!t)flushed=q->watermark;
    __syncthreads();
    const int np=q->np[layer&1];
    bool fault=t<n&&m.slot_block[t]<0;
    int b=fault?m.slot_stamp[t]-layer*int(m.n_blocks):-1;
    int match=-1;
    if(fault && b<flushed && layer==q->target[layer&1]) {
        for(int j=0;j<np;++j) if(q->pred[layer&1][j]==b){match=j;want[j]=1;break;}
    }
    const int frame=fault && b<flushed && match<0 ? depot_pin(q->depot,m.slot_block[t],depot_key(q->page_base,layer,b)):-1;
    const bool direct=frame<0 && fault && b<flushed && match<0 && in_prompt(q->depot,q->slot,layer,b,m.ctl);
    bool local=direct || frame>=0 || (fault && b<flushed && match<0 && cached(q,layer,b));
    bool from_ssd=fault && b<flushed && match<0 && !local;
    // The immutable prefix or the append ring supplies this entire
    // window. No storage command, run scan or queue synchronization.
    if(!np && !__syncthreads_or(from_ssd)) {
        const int misses=__syncthreads_count(fault);
        const int reuse=__syncthreads_count(local);
        if(t<n)q->index[t]=!fault?-2:direct?PromptHit:frame>=0?-DepotIndex-frame:local?-128:-1;
        if(!t) {
            q->ops=0; q->expected=misses; q->cut=q->pagecut=0;
            stats[23]+=reuse;stats[13]+=misses-reuse;
        }
        return;
    }
    read[t]=from_ssd?b:-1;
    int pages=0,misses=0,hits=0,ops=0;
    int idx=block_scan(int(from_ssd),sums,pages);
    block_scan(int(fault),sums,misses);
    block_scan(int(match>=0),sums,hits);
    int local_hits;
    block_scan(int(local),sums,local_hits);
    // Runs don't cross a 32-input boundary or include unrequested bytes.
    bool start=from_ssd && (!(t&31)||read[t-1]<0||read[t-1]+1!=b);
    int op=block_scan(int(start),sums,ops);
    if(start) {q->pos[op]=idx;q->off[op]=uint64_t(layer*(r.capacity/10240)+q->page_base+b)*1024;}
    if(!t)q->pos[ops]=pages;
    if(t<n)q->index[t]=!fault?-2:direct?PromptHit:frame>=0?-DepotIndex-frame:local?-128:from_ssd?idx:match>=0?-3-match:-1;
    __syncthreads();
    auto begin=disk_gtimer_ns();
    if(np && gpu_ring_finish(r)){v2_fail(d,abort_word,stats);return;}
    if(!t && np)stats[12]+=disk_gtimer_ns()-begin;
    for(int j=t/32;j<np;j+=RT/32) if(want[j]) {
        copy_vec16(q->saved+j*1024,r.data+j*1024,1024,t%32,32);
    }
    __syncthreads();
    if(!t) {
        q->np[layer&1]=0; q->expected=misses; q->ops=ops;
        stats[8]+=pages;stats[10]+=hits;stats[23]+=local_hits;stats[13]+=misses-pages-hits-local_hits;stats[15]+=ops;
        q->begin=disk_gtimer_ns();
    }
    __syncthreads();
    // GPU partitions the *coalesced* runs. Never split a contiguous request.
    int cut=alt.data && ops>=split_at ? (ops+1)/2 : ops;
    const int pagecut=q->pos[cut];
    if(!t){q->cut=cut;q->pagecut=pagecut;}
    if(cut<ops)for(int k=t;k<=ops-cut;k+=blockDim.x)q->pos2[k]=q->pos[cut+k]-pagecut;
    __syncthreads();
    if(cut && gpu_ring_issue(r,q->off,cut,q->pos)){v2_fail(d,abort_word,stats);return;}
    if(cut<ops && gpu_ring_issue(alt,q->off+cut,ops-cut,q->pos2)){
        gpu_ring_finish(r,q->pos);
        v2_fail(d,abort_word,stats);
    }
}
__global__ void v4_finish(KvStreamMap m,KvDiskDev d,GpuRing r,GpuRing alt,PageBatch* q,
                          Counter* stats,Counter* abort_word) {
    if(__syncthreads_or(*r.error||(!threadIdx.x && d.doorbell->failed)||m.ctl[3]||m.ctl[2]!=q->expected)){
        v2_fail(d,abort_word,stats);return;
    }
    if(q->ops){
        auto begin=disk_gtimer_ns();
        int a=gpu_ring_finish(r,q->pos);
        int b=q->cut<q->ops?gpu_ring_finish(alt,q->pos2):0;
        if(a||b){v2_fail(d,abort_word,stats);return;}
        if(!threadIdx.x) {
            auto end=disk_gtimer_ns();
            stats[11]+=end-begin;stats[16]+=end-q->begin;
        }
    }
}
__device__ __forceinline__ void v4_scatter_part(KvStreamMap m,QsaAttnPools slots,KvHostPools h,GpuRing r,GpuRing alt,PageBatch* q,
                            const uint16_t* ks,const uint16_t* vs,Counter* stats,int layer,uint8_t* stage,const Views& views) {
    if(stats[14] || *r.error || (alt.data && *alt.error)) return;
    for(int i=blockIdx.x;i<m.ctl[11];i+=gridDim.x) {
        int j=q->index[i];
        if(j==-2)continue;
        int b=m.slot_stamp[i]-layer*int(m.n_blocks),sl=m.slot_ref[i];
        // A clean GPU replica outranks the mapped backing. Without one,
        // committed prefix misses never issue an NVMe command.
        if (j<=-64 && j>=-71) {
            const auto* src=q->saved+size_t(-64-j)*1024;
            v2_move(slots,sl,src,src+512,ks+b*32,vs+b*32,threadIdx.x,blockDim.x);
            continue;
        }
        if(j==-128 && b<q->keep) {
            const auto* src=q->pinned+(size_t(layer)*q->keep+b)*1024;
            v2_move(slots,sl,src,src+512,ks+b*32,vs+b*32,threadIdx.x,blockDim.x);
            if(!threadIdx.x)atomicAdd(stats+19,1ull);
            continue;
        }
        if(j==PromptHit) {
            const auto& info=q->depot->window;
            const int id=q->slot;
            const int plane=PromptPages::plane(id,layer,info.bands);
            const int physical=layer<info.bands?b:(info.slot[id].start+b)&(info.pages-1);
            const auto chunk=info.gpu[plane*info.chunks+physical/PromptPages::group];
            const int offset=chunk.k ? physical%PromptPages::group : physical;
            const int t=threadIdx.x;
            const int z=t&31;
            if(t<64) {
                auto* dst=const_cast<uint8_t*>(t<32?slots.k_q4:slots.v_q4);
                auto* src=chunk.k ? (t<32?chunk.k:chunk.v)
                                  : info.mapped+size_t(2*plane+(t>=32))*info.pages*576;
                auto* out=reinterpret_cast<uint4*>(dst+size_t(sl)*576);
                auto* in=reinterpret_cast<const uint4*>(src+size_t(offset)*576);
                out[z]=in[z];
                if(z<4)out[z+32]=in[z+32];
                if(!t)atomicAdd(q->depot->stats+(chunk.k?DReadGpu:DReadHost),1ull);
            }
            continue;
        }
        if(q->depot && (j<=-DepotIndex || q->victim[i]>=0)) {
            const int old=q->victim[i];
            const bool hit=j<=-DepotIndex;
            __shared__ int frame;
            if(!threadIdx.x)frame=hit?-DepotIndex-j:depot_claim(q->depot);
            __syncthreads();
            if(frame>=0) {
                auto* k=const_cast<uint8_t*>(slots.k_q4)+size_t(sl)*576;
                auto* v=const_cast<uint8_t*>(slots.v_q4)+size_t(sl)*576;
                int* victim=old<0?nullptr:views.t[old/Pages]+old%Pages;
                depot_exchange(q->depot,frame,hit,k,v,ks,vs,b,victim,
                                old<0?0:depot_key(q->page_base,old/Pages,old%Pages));
            }
            __syncthreads();
            if(hit)continue;
        }
        if(q->idx && j!=-128 && q->victim[i]>=0) {
            auto* idx=q->idx;
            __shared__ int extra;
            if(!threadIdx.x)extra=atomicAdd(&idx->parked,1);
            __syncthreads();
            if(extra>=0 && extra<idx->reserve.count) {
                const int t=threadIdx.x;
                uint8_t* dst=idx->reserve.base+size_t(extra)*1024;
                if(t<64) {
                    const uint16_t* words=reinterpret_cast<const uint16_t*>(t<32?slots.k_q4:slots.v_q4)+(sl*32+(t&31))*9;
                    uint4 moved;
                    #pragma unroll
                    for(int z=0;z<8;z++)reinterpret_cast<uint16_t*>(&moved)[z]=words[1+z];
                    reinterpret_cast<uint4*>(dst)[t]=moved;
                }
                if(!t){
                    idx->slots[q->victim[i]]=dst;
                    atomicAdd(stats+25,1ULL);
                }
            }
            __syncthreads();
        }
        if(j==-128 && q->victim[i]>=0) {
            // The requested cold page owns a unique 1 KiB span. Once consumed,
            // park the evicted slot there. Scales remain in the immutable
            // host arrays. Distinct LRU victims cannot be in this request set.
            const int t=threadIdx.x,key=layer*Pages+b,old=q->victim[i];
            auto* index=q->idx;
            auto* spare=reinterpret_cast<uint4*>(index->slots[key]);
            if(t<64){
                const int z=t&31;
                auto* dest=reinterpret_cast<uint16_t*>(const_cast<uint8_t*>(t<32?slots.k_q4:slots.v_q4))+(sl*32+z)*9;
                const uint4 incoming=spare[t];
                uint4 moved;
                #pragma unroll
                for(int x=0;x<8;x++)reinterpret_cast<uint16_t*>(&moved)[x]=dest[1+x];
                dest[0]=(t<32?ks:vs)[b*32+z];
                #pragma unroll
                for(int x=0;x<8;x++)dest[1+x]=reinterpret_cast<const uint16_t*>(&incoming)[x];
                spare[t]=moved;
            }
            __syncthreads();
            if(!t) {
                index->slots[old]=reinterpret_cast<uint8_t*>(spare);
                index->slots[key]=nullptr;
                atomicAdd(stats+24,1ULL);
            }
            __syncthreads();
        } else if(j==-1) {
            int a=h.ring_blocks>0 ? b%h.ring_blocks:b;
            v2_move(slots,sl,h.k_q+a*512,h.v_q+a*512,h.k_scale+a*32,h.v_scale+a*32,threadIdx.x,blockDim.x);
        } else {
            auto* src=j==-128?q->idx->slots[layer*Pages+b]:(j>=q->pagecut?(q->slow?stage:alt.data)+(j-q->pagecut)*1024:(j>=0?r.data+j*1024:q->saved+(-j-3)*1024));
            v2_move(slots,sl,src,src+512,ks+b*32,vs+b*32,threadIdx.x,blockDim.x);
        }
    }
}
__global__ void v4_scatter(KvStreamMap m,QsaAttnPools slots,KvHostPools h,GpuRing r,GpuRing alt,PageBatch* q,
                            const uint16_t* ks,const uint16_t* vs,Counter* stats,int layer,uint8_t* stage,const __grid_constant__ Views views) {
    v4_scatter_part(m,slots,h,r,alt,q,ks,vs,stats,layer,stage,views);
}
// Causal two-QSA-layer lookahead. Both selection and miss masks contain
// information up to (and including) the source, never the future target.
__device__ __forceinline__ unsigned current_bits(const PageBatch* q,int b) {
    if(unsigned(b)>=Pages)return 0u;
    const auto x=q->trace[b];return x.x==q->step?x.y:0u;
}
__device__ __forceinline__ float fault_score(const Network* net,unsigned sel,unsigned miss,
        unsigned aux,int layer,int h) {
    const int prior=__popc(miss & ((1u<<layer)-1u));
    float z=net->base[layer][h]+net->selected[sel][h]+net->fault[miss][h];
    z+=float((miss>>layer)&1u)*net->tail[0][h]+float(min(3,prior))*(1.f/3.f)*net->tail[1][h];
    z+=float(aux&7u)*.25f*net->tail[2][h]+float((aux>>3)&7u)*.25f*net->tail[3][h];
    z+=float((aux>>6)&3u)*.5f*net->tail[4][h]+float((aux>>8)&3u)*.5f*net->tail[5][h];
    z+=float((aux>>10)&1u)*net->tail[6][h]+float((aux>>11)&1u)*net->tail[7][h];
    float r=fmaxf(z,0.f)*net->out[h];
    unsigned lanes=(threadIdx.x&16)?0xffff0000u:0x0000ffffu;
    #pragma unroll
    for(int k=8;k;k/=2)r+=__shfl_down_sync(lanes,r,k,16);
    return r+net->bias;
}
__global__ void predict_score(KvStreamMap m,PageBatch* q,int* next,int layer,float floor) {
    const int i=threadIdx.x&15;
    const int j=(blockIdx.x*blockDim.x+threadIdx.x)/16;
    if(j>=m.ctl[11]||j>=MaxCandidates||m.ctl[3])return;
    const int b=m.slot_stamp[j]-layer*int(m.n_blocks);
    if(unsigned(b)>=m.n_blocks || b>q->cur-256 || next[b]>=0 || cached(q,layer+2,b))return;
    const unsigned bits=current_bits(q,b);
    int neighbors=0,misses=0;
    #pragma unroll
    for(int k=-3;k<=3;k++)if(k) {
        const unsigned mask=current_bits(q,b+k);
        neighbors+=(mask>>layer)&1u;
        misses+=(mask>>(layer+16))&1u;
    }
    const int near=(b>0 && next[b-1]>=0)+(b+1<m.n_blocks && next[b+1]>=0);
    const int far=(b>1 && next[b-2]>=0)+(b+2<m.n_blocks && next[b+2]>=0);
    const unsigned aux=min(4,neighbors)|(min(4,misses)<<3)|(near<<6)|(far<<8)
                       |(int(b<128)<<10)|(int(q->cur-b<4096)<<11);
    const float logit=fault_score(&q->net,bits&255u,(bits>>16)&255u,aux,layer,i);
    if(!i && logit>=floor) {
        const unsigned u=__float_as_uint(logit);
        const unsigned ord=(u&0x80000000u)?~u:(u^0x80000000u);
        q->scored[atomicAdd(&q->qualifying,1)]=(uint64_t(ord)<<32)|~unsigned(b);
    }
}
// Bounded producer, consumes the two-layer-ahead page directory as of this point.
// Does not insert into LRU or modify attention selection. Byte-level reads are
// delayed until the current demand batch has vacated its registered buffer.
__global__ void predict_submit(KvDiskDev d,GpuRing r,PageBatch* q,int layer,
                               int budget,Counter* stats,Counter* abort_word) {
    const int t=threadIdx.x;
    if(__syncthreads_or(*r.error||(!t && d.doorbell->failed))) return;
    __shared__ int flushed,used;
    __shared__ unsigned long long keys[MaxCandidates];
    int n=q->qualifying;
    if(n<0||n>MaxCandidates){v2_fail(d,abort_word,stats);return;}
    if(!t) {
        flushed=int(d.flushed_blocks[2]);used=0;stats[18]+=n;
    }
    __syncthreads();
    for(int j=t;j<n;j+=blockDim.x){
        uint64_t key=q->scored[j];
        int b=int(~unsigned(key));
        keys[j]=b<flushed?key:0;
    }
    __syncthreads();
    // Only pages above threshold participate. Sort descending on score,
    // ascending on page for deterministic ties; skip ranks beyond budget.
    for(int j=t;j<n;j+=blockDim.x) {
        auto key=keys[j];
        if(!key)continue;
        int rank=0;
        for(int k=0;k<n && rank<budget;++k)rank+=keys[k]>key;
        if(rank<budget){
            int b=int(~unsigned(key));
            q->pred[layer&1][rank]=b;
            q->off[rank]=uint64_t((layer+2)*(r.capacity/10240)+q->page_base+b)*1024;
            atomicMax(&used,rank+1);
        }
    }
    __syncthreads();
    if(!t){q->np[layer&1]=used;q->target[layer&1]=layer+2;stats[9]+=used;}
    __syncthreads();
    if(used && gpu_ring_issue(r,q->off,used))v2_fail(d,abort_word,stats);
}
bool v2_run(MfState cur,KvStreamMap m,KvDiskDev d,QsaAttnPools slots,KvHostPools host,int layer,
            int64_t rows,cudaStream_t cs,Counter* abort_word) {
    auto& p=*cur.pool;
    if(!p.ring.data || rows<=0) return false;
    if(layer!=cur.layer || d.doorbell!=p.door || d.half_code_bytes!=512 || d.half_scale_bytes!=64 ||
       ((uintptr_t(slots.k_q4)|uintptr_t(slots.v_q4))&15u) || !p.mapped[layer][0]) {
        std::fprintf(stderr,"V2 unsupported disk setup, layer=%d rows=%lld\n",layer,(long long)rows);
        std::exit(2);
    }
    auto* ks=p.mapped[layer][0];auto* vs=p.mapped[layer][1];
    auto ring=(layer&1)&&p.odd.data?p.odd:p.ring;
    const bool eligible=layer+2<Layers && p.budget && !p.mirror[layer+2];
    if(eligible)predict_score<<<128,128,0,cs>>>(m,p.q,p.views.t[layer+2],layer,p.threshold);
    if(p.mirror[layer]){
        hot_decode<<<96,128,0,cs>>>(m,d,slots,host,p.q,p.mirror[layer],ks,vs,cur.counts,abort_word);
    } else {
    v4_finish<<<1,128,0,cs>>>(m,d,ring,p.lane2,p.q,cur.counts,abort_word);
    v4_scatter<<<96,128,0,cs>>>(m,slots,host,ring,p.lane2,p.q,ks,vs,cur.counts,layer,d.stage_codes,p.views);
    }
    if(eligible)predict_submit<<<1,256,0,cs>>>(d,ring,p.q,layer,p.budget,cur.counts,abort_word);
    check("V2 GPU storage");
    return true;
}

MfState mf_access(KvStreamMap m,const int32_t* ids,const int32_t* steps,
               int rows,int cap,const QsaShapes& s,cudaStream_t cs,bool warm,KvDiskDev d={},unsigned long long* abort_word=nullptr,
               QsaSegTable seg={},int slot=-1){
    auto cur=mf_find(m);
    int limit=(int)std::min<int64_t>(m.n_slots,kv_stream_window_blocks(s,rows));
    mf_collect<<<1,RT,0,cs>>>(m,ids,steps,rows,cap,s.page_size,limit,cur.layer,(!warm && cur.pool->ring.data)?cur.pool->q:nullptr,d,seg,slot);
    check("MFlashKV collect");
    if(!warm && cur.pool->ring.data && !cur.pool->mirror[cur.layer]) {
        v4_start<<<1,RT,0,cs>>>(m,d,(cur.layer&1)&&cur.pool->odd.data?cur.pool->odd:cur.pool->ring,cur.pool->lane2,cur.pool->split_at,cur.pool->q,cur.layer,cur.counts,abort_word);
        check("early submit");
    }
    mf_ok(mf::access_lru(cur.lru,m.slot_stamp,m.ctl+10,limit,m.slot_ref,
                       cur.miss,cur.pool->evicted,cs),"access_lru");
    mf_publish<<<1,RT,0,cs>>>(m,cur.pool->views,cur.layer,cur.pool->q,cur.miss,cur.pool->evicted,cur.counts,warm,steps,!warm,cur.pool->budget!=0);
    check("MFlashKV publish");
    return cur;
}

} // namespace
// This model predicts disk demand only. It never alters attention logits.
void look_guide(const KvStreamMap&,float*,const int32_t*,void*){}
uint8_t* nn_host(const void* key,int layer){
    std::lock_guard<std::mutex> lk(mf_lock);
    for(auto& entry:v2_pools)
        if(entry.second.door==key)return entry.second.hbuf[layer];
    return nullptr;
}
void nn_stage(const void* key,int layer,const QsaAttnPools& stage,int count,void* stream) {
    std::lock_guard<std::mutex> lk(mf_lock);
    for(auto& entry:v2_pools) {
        auto& p=entry.second;
        if(p.door!=key) continue;
        if(!p.mirror[layer] || count>Pages || count<0)std::abort();
        hot_stage<<<192,128,0,static_cast<cudaStream_t>(stream)>>>(stage,count,p.mirror[layer],
            p.mapped[layer][0],p.mapped[layer][1]);
        check("warm-layer staging");return;
    }
    std::abort();
}

// The single-session owner stops submitting work before a reset. Drain
// nonblocking decode streams before invalidating or freeing prefill buffers.
// No device wait is performed while holding the cross-rank metadata mutex.
void miss_drop(const void* key,const void* owner=nullptr) {
    int dev=-1; CacheIndex* index=nullptr;
    {
        std::lock_guard<std::mutex> lk(mf_lock);
        for(auto& [door,p]:v2_pools) {
            if(!p.idx || (key && p.door!=key) || !p.borrower || (owner && p.borrower!=owner))continue;
            dev=p.device;index=p.idx;break;
        }
    }
    if(!index)return;
    int old=-1;mf_ok(cudaGetDevice(&old),"drop owner");
    if(dev!=old)mf_ok(cudaSetDevice(dev),"drop owner");
    mf_ok(cudaDeviceSynchronize(),"drain TP decode streams");
    mf_ok(cudaMemset(index,0,sizeof(int)),"discard decode index");
    mf_ok(cudaStreamSynchronize(nullptr),"retire index");
    if(dev!=old)mf_ok(cudaSetDevice(old),"restore device");
    std::lock_guard<std::mutex> lk(mf_lock);
    for(auto& [door,p]:v2_pools) if(p.idx==index)p.borrower=nullptr;
}
// The mapped prompt window can shrink between two grouped admissions.
void detach_prompt(const void* key) {
    std::shared_ptr<RankTransport> active;
    {
        std::lock_guard<std::mutex> lk(mf_lock);
        const auto it=v2_pools.find(key);
        if(it!=v2_pools.end())active=it->second.io;
    }
    if(active)active->cache.detach();
}
void miss_retire(const void* owner) {
    miss_drop(nullptr,owner);
    int dev;
    mf_ok(cudaGetDevice(&dev),"retire workspace rank");
    std::shared_ptr<RankTransport> active;
    {
        std::lock_guard<std::mutex> lk(mf_lock);
        for(auto& [door,p]:v2_pools) if(p.device==dev && p.io && p.io->cache.owner==owner) {
            active=p.io; break;
        }
    }
    if(active)active->cache.detach();
}
int miss_window(const void*);
bool miss_next(const void*,int,int,int,const uint8_t*&);
bool miss_fill(KvDiskBacking& disk,const void* owner,uint8_t** ptr,const size_t* sizes,void* stream) {
    const auto key=disk.dev_for_layer(0).doorbell;
    Pool* pool=nullptr;
    int dev; mf_ok(cudaGetDevice(&dev),"fill rank");
    {
        std::lock_guard<std::mutex> lk(mf_lock);
        auto it=v2_pools.find(key);
        if(it==v2_pools.end() || it->second.device!=dev)return true;
        pool=&it->second;
    }
    auto& p=*pool;
    const auto cs=static_cast<cudaStream_t>(stream);
    if(p.io->cache.d)return p.io->cache.attach(owner,ptr,sizes,cs,p.door,p.disk_slot,p.ctl);
    if(!p.idx)return true;
    Spans buf{};
    int capacity=0;
    for(int i=0;i<8;++i){
        if(!ptr[i]||!sizes[i])continue;
        if(uintptr_t(ptr[i])%16 || sizes[i]>(4ull<<30))return false;
        for(int j=0;j<i;++j)if(ptr[j] && uintptr_t(ptr[i])<uintptr_t(ptr[j])+sizes[j] &&
             uintptr_t(ptr[j])<uintptr_t(ptr[i])+sizes[i])return false;
        buf.data[i]=ptr[i];
        buf.pages[i]=int(sizes[i]/1024);
        capacity+=buf.pages[i];
    }
    if(!capacity)return true;
    if(p.overflow){
        buf.data[8]=p.overflow;
        buf.pages[8]=65536;
        capacity+=65536;
    }
    int bounds[Layers]{};
    const auto start=std::chrono::steady_clock::now();
    mf_ok(cudaMemsetAsync(p.idx,0,sizeof(CacheIndex),cs),"initialize index");
    int read=0,used=0;
    const int window=miss_window(key);
    // Rank layers by historical demand in the training trace.
    for(int l:{0,1,9,8,6,7,5,2,4,3}) {
        if(p.mirror[l])continue;
        const int first_unwritten=bounds[l]=int(disk.flushed_blocks(l));
        if(first_unwritten<0 || first_unwritten>Pages || !p.views.t[l])return false;
        for(int off=0;off<first_unwritten;off+=window) {
            if(used>=capacity)break;
            int count=std::min(window,first_unwritten-off);
            map_cold<<<1,RT,0,cs>>>(p.idx,buf,p.views.t[l],l,off,count);
            const uint8_t* data=nullptr;
            if(!miss_next(key,l,off,count,data)){
                mf_ok(cudaStreamSynchronize(cs),"decline incomplete warm data");
                return false;
            }
            fill_cold<<<384,128,0,cs>>>(p.idx,data,l,off,count);
            mf_ok(cudaMemcpyAsync(&used,&p.idx->used,sizeof(int),cudaMemcpyDeviceToHost,cs),"active pages");
            mf_ok(cudaStreamSynchronize(cs),"finish cold staging");
            read+=count;
        }
    }
    // Only unused 1 KiB slots at the very end of the device extension.
    // These retain victims of ring/disk fills, which do not free a cold slot.
    CacheIndex::Reserve reserve{};
    if(p.overflow && capacity>used){
        reserve.count=std::min(65536,capacity-used);
        reserve.base=p.overflow+size_t(65536-reserve.count)*1024;
    }
    mf_ok(cudaMemcpyAsync(&p.idx->reserve,&reserve,sizeof(reserve),cudaMemcpyHostToDevice,cs),"victim reserve");
    mf_ok(cudaMemcpyAsync(p.idx->bound,bounds,sizeof(bounds),cudaMemcpyHostToDevice,cs),"committed prefix");
    const int enabled=1;
    mf_ok(cudaMemcpyAsync(p.idx,&enabled,sizeof(int),cudaMemcpyHostToDevice,cs),"arm index");
    mf_ok(cudaStreamSynchronize(cs),"enable index");
    {
        std::lock_guard<std::mutex> lk(mf_lock);
        p.borrower=owner;
    }
    const double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
    std::fprintf(stderr,"MISS_POOL device=%d capacity=%d used=%d read=%d ms=%.3f\n",dev,capacity,std::min(capacity,used),read,ms);
    return true;
}

void pp_release(const void*);
void v2_begin(const void* key,int fd,int layers,int64_t blocks,int64_t bytes,int Slots,int disk_slot,uint8_t* local,int resident,KvDiskBacking* backing) {
    if(bytes!=1024) return;
    int dev; mf_ok(cudaGetDevice(&dev),"rank");
    std::lock_guard<std::mutex> lk(mf_lock);
    for(const auto& [_,other]:v2_pools) if(other.device==dev && (other.disk_slot==disk_slot || other.blocks!=blocks)) {
        std::fprintf(stderr,"Duplicate GPU/disk slot assignment\n"); std::exit(2);
    }
    if(Slots<5120 || Slots>=blocks || Slots%1024 || fd<0 || !key || layers!=Layers ||
       (blocks!=65536 && blocks!=131072 && blocks!=262144) || disk_slot<0 || disk_slot>=16 || v2_pools.count(key)){
        std::fprintf(stderr,"Invalid V2 geometry or disk fd=%d layers=%d blocks=%lld\n",fd,layers,(long long)blocks);
        std::exit(2);
    }
    auto& p=v2_pools[key];
    p.door=key;
    p.backing=backing;
    p.disk_slot=disk_slot;
    p.device=dev;
    p.blocks=int(blocks);
    // Placement is shared by exact reads, speculative reads and eviction.
    p.prefix=resident;

    p.warm=std::clamp(std::getenv("V2_WARM")?atoi(std::getenv("V2_WARM")):16,0,30);
    p.budget=std::clamp(std::getenv("V2_PAGES")?atoi(std::getenv("V2_PAGES")):0,0,Budget);
    p.threshold=std::getenv("NN_LOGIT")?std::atof(std::getenv("NN_LOGIT")):-0.75f;

    {
        std::string err;
        if(auto* n=std::getenv("KV_SPLIT_AT");n && std::atoi(n)){
            p.split_at=std::clamp(std::atoi(n),2,1024);
            if(p.budget || !gpu_ring_create(p.lane2,fd,dev,err,false,0,1)){
                std::fprintf(stderr,"cannot set up GPU split with prefetch or invalid endpoint %s\n",err.c_str());std::exit(2);
            }
        }
        if(!p.budget && !p.split_at) for (const auto& [other_key,other] : v2_pools) {
            if (other_key!=key && other.device==dev && !other.budget && !other.split_at && other.io) {
                p.io=other.io;
                break;
            }
        }
        if(!p.io) {
            p.io=std::make_shared<RankTransport>();
            p.io->cache.open(dev);
            if(!gpu_ring_create(p.io->read,fd,dev,err) ||
               !gpu_ring_create(p.io->write,fd,dev,err,true,0,0,&p.io->read) ||
               (p.budget && !gpu_ring_create(p.odd,fd,dev,err,false,0,0,&p.io->read))) {
                std::fprintf(stderr,"GPU transport unavailable on %d: %s\n",dev,err.c_str());
                std::exit(2);
            }
            // Separate completion memory per lane, but the same two fixed
            // file capabilities. Only one layer at a time may use each lane.
            if (auto* value = std::getenv("BKV_LANES"); value && !p.split_at && !p.budget)
                p.io->lanes = std::clamp(atoi(value), 1, 3);
            for (int i=1; i<p.io->lanes; ++i) {
                if (!gpu_ring_create(p.io->aux[i-1],fd,dev,err,false,0,i,&p.io->read)) {
                    std::fprintf(stderr,"GPU transport lane %d on %d unavailable: %s\n", i,dev,err.c_str());
                    std::exit(2);
                }
            }
        }
        int lane = disk_slot % p.io->lanes;
        p.ring=lane ? p.io->aux[lane-1] : p.io->read;
        p.writer=p.io->write;
        const auto stride=p.ring.capacity/10240;
        if (uint64_t(disk_slot+1)*blocks>stride)std::abort();
        std::fprintf(stderr,"FLASH_SLOT device=%d slot=%d first=%d stride=%d pages=%d resident=%d refs=%d\n",
                    dev,disk_slot,disk_slot*p.blocks,int(stride),p.blocks,Slots,int(p.io.use_count()));
    }
    if(std::getenv("NN_HOT")&&std::atoi(std::getenv("NN_HOT"))){
        if(!p.ring.data)std::abort();
        const int count=std::atoi(std::getenv("NN_HOT"));
        if(count!=2 && count!=4 && count!=8)std::abort();
        for(int l=0;l<10;l++){
            if(count==2 && l>1)continue;
            if(l!=0 && l!=1 && l!=8 && l!=9 && (count!=8 || l==3 || l==4))continue;
            mf_ok(cudaHostAlloc(&p.hbuf[l],size_t(Pages)*1024,cudaHostAllocMapped),"allocate host layer");
            mf_ok(cudaHostGetDevicePointer(&p.mirror[l],p.hbuf[l],0),"GPU view of host layer");
        }
        std::fprintf(stderr,"NN_HOT GPU %d layers=%d bytes=%lld\n",dev,count,268435456LL*count);
    }
    mf_ok(mf::create_lru(&p.lru,Layers*int(blocks),Layers*Slots),"create shared LRU");
    if(blocks==65536 && Slots==5120 && !p.budget && !p.split_at &&
       DepotOwner::knob("BKV_MAIN_NEURAL",0,0,1) &&
       DepotOwner::knob("BKV_REQUIRED_SLOTS",0,0,16)==12){
        mf_ok(cudaMalloc(&p.policy,sizeof(PolicyState)),"main neural state");
        mf_ok(cudaMemset(p.policy,0,sizeof(PolicyState)),"reset main neural state");
    }
    mf_ok(cudaMalloc(&p.miss,Slots*sizeof(bool)),"miss buffer");
    mf_ok(cudaMalloc(&p.evicted,Slots*sizeof(int)),"evictions");
    mf_ok(cudaMalloc(&p.q,sizeof(PageBatch)),"request buffer");
    auto init_ptr=std::make_unique<PageBatch>();
    auto& init=*init_ptr;
    init.pinned=local;init.keep=resident;init.slot=disk_slot;init.page_base=disk_slot*p.blocks;
    init.depot=p.io->cache.d;
    if(std::getenv("MISS_WORKSPACE") && std::atoi(std::getenv("MISS_WORKSPACE"))){
        mf_ok(cudaMalloc(&p.idx,sizeof(CacheIndex)),"allocate workspace index");
        mf_ok(cudaMemset(p.idx,0,sizeof(CacheIndex)),"zero workspace index");
        init.idx=p.idx;
        if(std::atoi(std::getenv("MISS_WORKSPACE"))==2)
            mf_ok(cudaMalloc(&p.overflow,65536ull*1024),"64 MiB GPU tail");
    }
    const float trained[]={
#include "weights.inc"
    };
    static_assert(sizeof(trained)==545*sizeof(float));
    for(int h=0;h<16;++h) {
        for(int l=0;l<8;l++)init.net.base[l][h]=trained[l*16+h]+trained[512+h];
        for(int k=0;k<8;k++)init.net.tail[k][h]=trained[(24+k)*16+h];
        init.net.out[h]=trained[528+h];
        for(int m=0;m<256;++m)for(int l=0;l<8;++l)if(m&(1<<l)){
            init.net.selected[m][h]+=trained[(8+l)*16+h];
            init.net.fault[m][h]+=trained[(16+l)*16+h];
        }
    }
    init.net.bias=trained[544];
    mf_ok(cudaMemcpy(p.q,&init,sizeof(init),cudaMemcpyHostToDevice),"predictor");
    std::fprintf(stderr,"NVFP4 faultMLP lookahead=2 rank=%d layers=%d slots=%d gpu_ring=%d budget=%d logit=%.5f warm=%d guide=%d\n",
            dev,layers,Slots*Layers,int(!!p.ring.data),p.budget,p.threshold,p.warm,p.guide);
}
bool v2_start_bulk(GpuRing& dest,int fd,int dev,int pages,std::string& err,const void* key) {
    std::lock_guard<std::mutex> lk(mf_lock);
    auto it=v2_pools.find(key);
    if(it==v2_pools.end() || it->second.device!=dev || !it->second.ring.owner){err="no ring to attach";return false;}
    return gpu_ring_create(dest,fd,dev,err,false,pages,0,&it->second.ring);
}
void v2_scales(const void* key,int layer,uint16_t* k,uint16_t* v,size_t size) {
    int dev; mf_ok(cudaGetDevice(&dev),"rank");
    std::lock_guard<std::mutex> lk(mf_lock);
    auto& p=v2_pools.at(key);
    if(p.device!=dev||size!=size_t(p.blocks)*64 || layer>=Layers||layer<0) std::abort();
    if(!p.ring.data) return;
    // These two vectors are fixed size for the entire disk lifetime.
    for(int j=0;j<2;++j) {
        auto* a=j?v:k;
        auto& reg=p.scale[layer][j];
        if(reg==a) continue;
        if(reg) std::abort();
        mf_ok(cudaHostRegister(a,size,cudaHostRegisterMapped),"pin scale vector");
        reg=a;
        mf_ok(cudaHostGetDevicePointer(&p.mapped[layer][j],a,0),"map scales");
    }
}
void v2_end(const void* key) {
    if(!key) return;
    std::lock_guard<std::mutex> lk(mf_lock);
    for(auto it=v2_pools.begin();it!=v2_pools.end();++it) {
        auto& p=it->second;
        if(p.door!=key) continue;
        int old; mf_ok(cudaGetDevice(&old),"device");
        mf_ok(cudaSetDevice(p.device),"owner");
        mf_ok(cudaDeviceSynchronize(),"retire GPU queue");
        if (!p.disk_slot && std::getenv("BKV_FILTER")) index_filter_report(p.device);
        p.backing->retire_prefix(p.device);
        pp_release(key);
        p.writer={};
        p.ring={};
        p.io.reset();
        if(p.lane2.data)gpu_ring_destroy(p.lane2);
        if(p.odd.data)gpu_ring_destroy(p.odd);
        for(auto& layer:p.scale) for(auto a:layer) if(a) mf_ok(cudaHostUnregister(a),"release scales");
        if(p.policy)mf_ok(cudaFree(p.policy),"free main neural state");
        mf_ok(mf::destroy_lru(p.lru),"destroy_lru");
        for(auto* b:p.hbuf)if(b)cudaFreeHost(b);
        if(p.overflow)cudaFree(p.overflow);
        if(p.idx)cudaFree(p.idx);
        cudaFree(p.evicted); cudaFree(p.miss); cudaFree(p.q);
        v2_pools.erase(it);
        mf_ok(cudaSetDevice(old),"restore");
        return;
    }
}

void mf_destroy_map(const KvStreamMap& m);
static void mf_cleanup_peer() {
    // The secondary TP worker does not call session_release on normal shutdown.
    // Close any leftover metadata pools once all inference graphs are retired.
    while (!mf_maps.empty()) {
        KvStreamMap rem{};
        rem.ctl=const_cast<int32_t*>(mf_maps.begin()->first);
        mf_destroy_map(rem);
    }
    while(!v2_pools.empty()) v2_end(v2_pools.begin()->second.door);
}
void mf_init_map(const KvStreamMap& m,int layer,const void* key) {
    static std::once_flag cleanup;
    std::call_once(cleanup,[]{std::atexit(mf_cleanup_peer);});
    MfState cur;
    cur.layer=layer;
    mf_ok(cudaGetDevice(&cur.rank),"getDevice");
    {
        std::lock_guard<std::mutex> lk(mf_lock);
        cur.pool=&v2_pools.at(key);
        if(cur.pool->device!=cur.rank || m.n_blocks!=cur.pool->blocks) std::abort();
        if(layer<0 || layer>=Layers || cur.pool->views.t[layer]) std::abort();
        cur.pool->views.t[layer]=m.page_table;
        cur.pool->ctl[layer]=m.ctl;
        cur.lru=cur.pool->lru;
        cur.miss=cur.pool->miss;
    }
    mf_ok(cudaMalloc(&cur.counts,Nstats*sizeof(unsigned long long)),"allocate counters");
    mf_ok(cudaMemset(cur.counts,0,Nstats*sizeof(unsigned long long)),"initialize counters");
    if(!layer) {
        // Do not let first-use kernel loading hold up the other rank's TP barrier.
        cudaFuncAttributes attr{};
        mf_ok(cudaFuncGetAttributes(&attr,v4_start),"warm early submit");
        mf_ok(cudaFuncGetAttributes(&attr,hot_stage),"warm hot stage");
        mf_ok(cudaFuncGetAttributes(&attr,hot_decode),"warm hot decode");
        mf_ok(cudaFuncGetAttributes(&attr,v4_finish),"warm queue");
        mf_ok(cudaFuncGetAttributes(&attr,v4_scatter),"warm scatter");
        mf_ok(cudaFuncGetAttributes(&attr,predict_score),"warm MLP");
        mf_ok(cudaFuncGetAttributes(&attr,predict_submit),"warm submit");
        mf_ok(cudaFuncGetAttributes(&attr,mf_collect),"warm collect");
        mf_ok(cudaFuncGetAttributes(&attr,mf_publish),"warm publish");
        mf_ok(cudaFuncGetAttributes(&attr,mf_warm_copy),"warm D2D");
        mf_ok(cudaFuncGetAttributes(&attr,mf_issue),"warm issue");
        mf_ok(mf::access_lru(cur.lru,m.slot_stamp,(const int*)cur.counts,
                std::min<int>(m.n_slots,8224),m.slot_ref,cur.miss,cur.pool->evicted,nullptr),"warm cooperative launch");
        mf_ok(cudaStreamSynchronize(nullptr),"warm cooperative sync");
    }
    std::lock_guard<std::mutex> lk(mf_lock);
    if(!mf_maps.emplace(m.ctl,cur).second) {std::fprintf(stderr,"MFlashKV duplicate stream map\n");std::exit(2);}
    if(!layer) std::fprintf(stderr,"MFlashKV official PureLRU dd5f9536 GPU %d, layer %d: %lld keys, %lld slots, shared K/V and scale pool\n",
        cur.rank,layer,Layers*(long long)m.n_blocks,Layers*(long long)m.n_slots);
}
void mf_destroy_map(const KvStreamMap& m) {
    MfState cur;
    {
        std::lock_guard<std::mutex> lk(mf_lock);
        auto it=mf_maps.find(m.ctl);
        if(it==mf_maps.end()) return;
        cur=it->second; mf_maps.erase(it);
    }
    int dev=0;
    mf_ok(cudaGetDevice(&dev),"current GPU");
    if(dev!=cur.rank) mf_ok(cudaSetDevice(cur.rank),"owner");
    unsigned long long n[Nstats]{};
    mf_ok(cudaMemcpy(n,cur.counts,sizeof(n),cudaMemcpyDeviceToHost),"fetch stats");
    std::fprintf(stderr,"MFlashKV stats gpu=%d layer=%d session=%d warm_calls=%llu warm_pages=%llu warm_fills=%llu decode_calls=%llu decode_pages=%llu decode_misses=%llu overflow=%llu cross_evict=%llu demand=%llu prefetched=%llu useful=%llu wait_ns=%llu pref_wait_ns=%llu ring_pages=%llu errors=%llu ops=%llu io_ns=%llu eligible=%llu qualifying=%llu mirrored=%llu early=%llu matched=%llu promoted=%llu scratch=%llu swaps=%llu parked=%llu\n",
        cur.rank,cur.layer,cur.pool->disk_slot,n[0],n[1],n[2],n[3],n[4],n[5],n[6],n[7],n[8],n[9],n[10],n[11],n[12],n[13],n[14],n[15],n[16],n[17],n[18],n[19],n[20],n[21],n[22],n[23],n[24],n[25]);
    if (n[29]) basalt::log::info("basalt","TP_PF rank=%d layer=%d slot=%d windows=%llu sent=%llu used=%llu",
        cur.rank,cur.layer,cur.pool->disk_slot,n[29],n[9],n[10]);
    if (n[26]) basalt::log::info("basalt","FLASH_BATCH rank=%d layer=%d lane_owner=%d batches=%llu peak_pages=%llu ready=%llu waves=%llu",
                               cur.rank,cur.layer,cur.pool->disk_slot,n[26],n[27],n[28],n[20]);
    cudaFree(cur.counts);
    if(dev!=cur.rank) mf_ok(cudaSetDevice(dev),"restore GPU");
}
// Bring a mixed HBM/host FP32 index into the idle TP output buffer
// once per prefill chunk, instead of across PCIe for every query tile.
__global__ void index_snapshot_128(const uint4* src, uint4* dst, int vectors) {
    for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<vectors;i+=blockDim.x*gridDim.x)
        dst[i]=src[i];
}
void index_snapshot(const float* src,float* dst,int64_t n,void* stream) {
    index_snapshot_128<<<256,256,0,static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const uint4*>(src),reinterpret_cast<uint4*>(dst),int(n/4));
    check("QSA index snapshot");
}

// Warm a contiguous prefix from the NVFP4 prefill stage while it still
// fits the resident budget. Refill a partly overwritten page after rewind.
__global__ void mark_span(KvStreamMap m, int layer, int first, int n) {
    for (int i=threadIdx.x; i<n; i+=blockDim.x) {
        m.slot_stamp[i]=layer*int(m.n_blocks)+first+i;
        m.slot_block[i]=-1;
    }
    if (!threadIdx.x) {m.ctl[2]=0;m.ctl[10]=n;}
}
__global__ void gather_hot(KvStreamMap m, const __grid_constant__ Runs r, int count) {
    for (int b=blockIdx.x; b<count; b+=gridDim.x) {
        const int sl=m.page_table[b];
        if (sl<0 || sl>=m.n_slots*Layers) {
            if (!threadIdx.x) atomicExch(m.ctl+10,1);
            continue;
        }
        for(int a=0;a<r.n;++a) {
            const auto* src=reinterpret_cast<const uint4*>(r.dst[a]+int64_t(sl)*r.len[a]);
            auto* dst=reinterpret_cast<uint4*>(const_cast<uint8_t*>(r.src[a])+int64_t(b)*r.len[a]);
            for (int i=threadIdx.x; i<r.len[a]/16; i+=blockDim.x) dst[i]=src[i];
        }
    }
}
static bool warm_prefix_enabled() {
    static const bool yes = std::getenv("BKV_PREFIX") && atoi(std::getenv("BKV_PREFIX"))==1;
    return yes;
}
bool mf_stage_hot(const KvStreamMap& m,const QsaAttnPools& slots,const KvHostPools& stage,
                  const QsaShapes& s,int64_t pos,void* stream) {
    const int n=int((pos+s.page_size-1)/s.page_size);
    if (!warm_prefix_enabled() || !n || n>m.n_slots) return false;
    auto cs=static_cast<cudaStream_t>(stream);
    mf_ok(cudaMemsetAsync(m.ctl+10,0,sizeof(int),cs),"reset gather status");
    gather_hot<<<192,64,0,cs>>>(m,runs_q4(slots,stage,s),n);
    int missing=1;
    mf_ok(cudaMemcpyAsync(&missing,m.ctl+10,sizeof(int),cudaMemcpyDeviceToHost,cs),"read gather status");
    mf_ok(cudaStreamSynchronize(cs),"finish gather");
    // A stale or evicted entry forces a complete restore from the canonical backing.
    return !missing;
}
void mf_warm(const KvStreamMap& m,const QsaAttnPools& slots,const KvHostPools& stage,
             const QsaShapes& s,int64_t pos,int64_t T,int64_t cap,const int32_t* ids,const int32_t* steps,void* stream) {
    const int first=int(pos/s.page_size), end=int((pos+T+s.page_size-1)/s.page_size);
    if (warm_prefix_enabled() && end<=m.n_slots && end>first) {
        auto cur=mf_find(m);
        auto cs=static_cast<cudaStream_t>(stream);
        const int n=end-first;
        mark_span<<<1,256,0,cs>>>(m,cur.layer,first,n);
        mf_ok(mf::access_lru(cur.lru,m.slot_stamp,m.ctl+10,n,m.slot_ref,cur.miss,
                             cur.pool->evicted,cs),"warm resident prefix");
        mf_publish<<<1,RT,0,cs>>>(m,cur.pool->views,cur.layer,cur.pool->q,cur.miss,cur.pool->evicted,
                                   cur.counts,true,nullptr,false,false);
        mf_warm_copy<<<192,64,0,cs>>>(m,runs_q4(slots,stage,s));
        check("MFlashKV prefix");
        return;
    }
    // Select a bounded suffix from each prefill chunk while those full pages
    // are still on this GPU, including scales. No SSD round trip is required.
    const int rows=(int)std::min<int64_t>(std::min<int64_t>(mf_find(m).pool->warm,T),m.n_slots/kv_stream_window_blocks(s,1));
    if(rows<=0) return;
    auto cs=static_cast<cudaStream_t>(stream);
    mf_access(m,ids+(T-rows)*cap,steps+(T-rows)*kStepCount,rows,(int)cap,s,cs,true);
    mf_warm_copy<<<96,128,0,cs>>>(m,runs_q4(slots,stage,s));
    check("MFlashKV prefill D2D");
}

#include "flash_batch.inc"

const void* flash_lane(const KvStreamMap& m) { return mf_find(m).pool->ring.owner; }
void flash_resolve_slot(KvStreamMap m, const QsaAttnPools& slots, const KvHostPools& host, KvDiskDev d,
                        int layer, const int32_t* ids, const int32_t* steps, int cap, const QsaShapes& s,
                        void* stream, QsaSegTable seg, int slot, bool submit) {
    auto cs=static_cast<cudaStream_t>(stream);
    auto* abort_word=wait_abort_device_word();
    const int rows=std::min(16,seg.n_rows);
    if (submit) mf_access(m,ids,steps,rows,cap,s,cs,false,d,abort_word,seg,slot);
    else if (!v2_run(mf_find(m),m,d,slots,host,layer,rows,cs,abort_word)) std::abort();
}
void kv_stream_resolve_disk(KvStreamMap m, const QsaAttnPools& slots, const KvHostPools& host, const KvDiskDev& disk,
                            int layer, const int32_t* ids, const int32_t* steps, int64_t n_q, int64_t cap,
                            const QsaShapes& s, void* stream) {
    if (disk.doorbell == nullptr || disk.dev_ctl == nullptr || m.ctl == nullptr || n_q <= 0 || cap <= 0) return;
    if (m.n_slots < RT) {
        basalt::log::error("basalt", "kv_stream_resolve_disk: %lld slots < %d resolve block", (long long) m.n_slots, RT);
        std::exit(1);
    }
    if (disk.fmt == kKvInt8 && s.n_head_kv * s.page_size * (s.head_dim / KV_Q8_GROUP) * 2 % 16 != 0) {
        basalt::log::error("basalt", "kv_stream_resolve_disk: a block's scale run must be a multiple of 16 bytes");
        std::exit(1);
    }
    unsigned long long* abort_word = wait_abort_device_word();
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    if (disk.fmt==kKvQ4) {
        auto cur=mf_access(m,ids,steps,(int)n_q,(int)cap,s,cs,false,disk,abort_word);
        if(v2_run(cur,m,disk,slots,host,layer,n_q,cs,abort_word)) return;
        mf_issue<<<1,RT,0,cs>>>(m,disk,layer);
    } else {
    launch_pdl(resolve_disk_kernel, dim3((unsigned) ((cap + RT - 1) / RT), (unsigned) n_q), dim3(RT), 0, cs, m, disk,
               layer, ids, steps, (int) cap, (int) s.page_size);
    }
    check("resolve disk");
    launch_pdl(disk_ring_wait_kernel, dim3(96), dim3(128), 0, cs, slots, host, disk, abort_word,
               (unsigned long long) kKvDiskWaitTimeoutNs);
    check("disk ring wait");
    launch_pdl(disk_copy_staging_kernel, dim3(96), dim3(128), 0, cs, slots, disk);
    check("disk copy staging");
}

#include "write_stage.inc"
#include "bulk_nvfp4.inc"

void kv_disk_pack_from_stage(const QsaAttnPools& stage, int64_t stage_off, int64_t count, const KvDiskDev& disk,
                             void* stream) {
    if (count <= 0) return;
    const unsigned blocks = (unsigned) std::min<int64_t>(count, 96);
    disk_pack_stage_kernel<<<blocks, 128, 0, static_cast<cudaStream_t>(stream)>>>(stage, stage_off, count, disk);
    check("disk pack stage");
}

void kv_disk_unpack_to_stage(const QsaAttnPools& stage, int64_t stage_off, int64_t count, const KvDiskDev& disk,
                             void* stream) {
    if (count <= 0) return;
    const unsigned blocks = (unsigned) std::min<int64_t>(count, 96);
    disk_unpack_stage_kernel<<<blocks, 128, 0, static_cast<cudaStream_t>(stream)>>>(stage, stage_off, count, disk);
    check("disk unpack stage");
}

void kv_disk_unpack_selected(const QsaAttnPools& stage, int64_t count, const KvDiskDev& disk, void* stream) {
    kv_disk_unpack_to_stage(stage, -1, count, disk, stream);
}

bool kv_disk_select_blocks(const QsaAttnPools& stage, const QsaAttnPools& resident, const QsaShapes& s,
                           int64_t n_blocks, int64_t rows, int64_t cap, const int32_t* ids, const int32_t* steps,
                           uint32_t* block_mask, void* stream, int fmt) {
    const auto cs = (cudaStream_t) stream;
    cudaError_t e = mark_selected_pages(ids, steps, rows, cap, n_blocks * s.page_size, (int) s.page_size, block_mask, cs);
    if (e == cudaSuccess && resident.page_table != nullptr) {
        const Runs planes = runs_of(stage, KvHostPools{}, fmt, s), slots = runs_of(resident, KvHostPools{}, fmt, s);
        ResidentRuns res{};
        for (int a = 0; a < slots.n; ++a) res.src[a] = slots.dst[a];
        res.page_table = resident.page_table;
        take_resident_pages<<<(unsigned) ((n_blocks + 7) / 8), 256, 0, cs>>>(planes, res, block_mask, (int) n_blocks,
                                                                             (int) s.page_size, (int) s.n_head_kv);
        e = cudaPeekAtLastError();
    }
    if (e == cudaSuccess) return true;
    (void) cudaGetLastError();
    basalt::log::error("basalt", "kv_stream: selecting disk blocks: %s", cudaGetErrorString(e));
    return false;
}

}  // namespace basalt::kernels
