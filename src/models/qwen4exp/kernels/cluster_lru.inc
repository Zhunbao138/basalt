// Included after the pinned upstream PureLRU implementation, where its private
// pool type is visible. Each y-row is one cluster and owns one disjoint pool.
// The original x coordinates and memory layout are unchanged.
#include "cluster_lru.hpp"

namespace basalt::kernels {
namespace {
namespace detail = mflashkv::cuda::lru_detail;
constexpr int cluster_width = 4;
struct ClusterGrid {
    detail::Pool pools[16];
    ClusterRequest request[16];
};

#include "main_policy.inc"

__global__ void __cluster_dims__(4, 1, 1) __launch_bounds__(detail::kThreads, 1)
cluster_access(const __grid_constant__ ClusterGrid g, int limit) {
    const int j = blockIdx.y;
    const auto& req = g.request[j];
    const int n = *req.count;
    if (n < 0 || n > limit) {
        __trap();
        return;
    }
    if (!n) return;
    if (auto* state=req.policy) {
        for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=gridDim.x*blockDim.x){
            const int key=req.keys[i];
            state->history[key]=mainnn::observe(state->history[key],state->step ? state->step-1 : 0);
        }
    }
    __shared__ detail::Shared s;
    __shared__ detail::MergeScratch scratch[detail::kThreads / detail::kBlockSize];
    // All blocks in this cluster take the same branch. A shorter session
    // cannot skip a barrier another session needs.
    if (n <= cluster_width * detail::kThreads)
        detail::access_batch<1, true>(g.pools[j], req.keys, req.slots, req.misses, n, s, scratch);
    else if (n <= cluster_width * detail::kThreads * 4)
        detail::access_batch<4, true>(g.pools[j], req.keys, req.slots, req.misses, n, s, scratch);
    else
        detail::access_batch<0, true>(g.pools[j], req.keys, req.slots, req.misses, n, s, scratch);
}
} // namespace

cudaError_t access_clusters(const ClusterRequest* input, int sessions, int limit, cudaStream_t stream) {
    if (!input || sessions < 1 || sessions > 16 || limit <= 0) return cudaErrorInvalidValue;
    ClusterGrid g{};
    bool enabled=false;
    for (int j = 0; j < sessions; ++j) {
        const auto& r = input[j];
        if (!r.lru || r.lru->num_slots < limit) return cudaErrorInvalidValue;
        if(r.policy) {
            if(r.lru->num_slots!=mainnn::Capacity || r.lru->num_keys!=10*65536 ||
               r.layer!=input[0].layer || r.prefix<0 || r.prefix>65536)
                return cudaErrorInvalidValue;
            enabled=true;
        }
        g.pools[j] = r.lru->pool;
        g.pools[j].evicted_keys = r.evicted;
        g.request[j] = r;
        g.request[j].lru = nullptr;
    }
    if(enabled && input[0].layer==0){
        clock_policy<<<sessions,1,0,stream>>>(g);
        classify<<<dim3(chunks,sessions),256,0,stream>>>(g);
        prefix_policy<<<sessions,Levels,0,stream>>>(g);
        reorder<<<dim3(chunks,sessions),256,0,stream>>>(g);
    }
    cluster_access<<<dim3(cluster_width, sessions), detail::kThreads, 0, stream>>>(g, limit);
    return cudaGetLastError();
}
} // namespace basalt::kernels
