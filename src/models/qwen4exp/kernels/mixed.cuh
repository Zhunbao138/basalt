#pragma once
#include <cstdlib>
#include <cstdio>
#include "basalt/models/qwen4exp/kernels/qsa_seg.hpp"
namespace basalt::kernels::ram_admission {
// Opt-in. Configuration is immutable for the lifetime of captured graphs.
inline int cut() {
    static const int value=[](){
        const char* v=std::getenv("BKV_DIRECT_CUT");
        const char* slots=std::getenv("BKV_REQUIRED_SLOTS");
        if(!v || !slots || std::atoi(slots)!=12)return 0;
        char* end=nullptr;
        long n=std::strtol(v,&end,10);
        if(!*v || *end || n<0 || n>256) {
            std::fprintf(stderr,"BKV_DIRECT_CUT must be 0..256\n");
            std::exit(2);
        }
        return int(n);
    }();
    return value;
}
__device__ __forceinline__ bool eligible(const QsaSegSlot& s) {
    return s.kv_fp4 && s.k_q4 && s.v_q4 && s.map.ctl &&
           s.page_table==s.map.page_table && s.map.n_blocks==65536 &&
           s.map.n_slots==5120 && !s.host.ring_blocks &&
           s.host.k_q4 && s.host.v_q4;
}
inline bool geometry(const QsaShapes& s){
    return s.n_head==8 && s.n_head_kv==1 && s.page_size==4 && s.head_dim==256;
}
} // namespace basalt::kernels::ram_admission
