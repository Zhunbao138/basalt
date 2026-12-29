#pragma once
#include <mflashkv/lru/cuda.hpp>

#include "main_score.cuh"
namespace basalt::kernels {
struct PolicyState {
    unsigned step,rerank;
    unsigned history[65536*10];
    unsigned short ranks[mainnn::Capacity]; // bin and stable intra-tile offset
    int offsets[mainnn::Capacity/256][mainnn::Levels];
};

struct ClusterRequest {
    mflashkv::cuda::PureLRU* lru;
    const int* keys;
    const int* count;
    int* slots;
    bool* misses;
    int* evicted;
    PolicyState* policy{};
    int prefix{},layer{};
};
cudaError_t access_clusters(const ClusterRequest* input, int sessions, int limit, cudaStream_t stream);
} // namespace basalt::kernels
