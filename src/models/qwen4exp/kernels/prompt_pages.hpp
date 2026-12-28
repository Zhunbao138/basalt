#pragma once
#include <cstdint>
namespace basalt::kernels {
// Logical pages contain four KV tokens. Each plane spans one full context
// per layer. Placement of 64 adjacent pages is decided together.
struct PromptPages {
    static constexpr int group=64, slots=16, layers=10;
    struct Range { int start, first, end[layers]; };
    Range slot[slots];
    // Give early layers with many misses a plane per conversation.
    // When both prompts fit the lent GPU workspace, all layers can be
    // independent. The same physical ceiling applies at every batch size.
    static constexpr int max_bands=layers, max_planes=28;  // <= 2016 MiB per GPU
    int bands, planes, pages, chunks;
#ifdef __CUDACC__
    __host__ __device__
#endif
    static constexpr int plane(int id,int layer,int n) {
        return id && layer<n ? layers+(id-1)*n+layer : layer;
    }
    const uint8_t* mapped;
    struct Pair { const uint8_t *k,*v; };
    Pair* gpu;  // indexed by physical layer and 256-token group
};
bool prompt_view(const void*,const uint8_t*&,PromptPages&);
}
