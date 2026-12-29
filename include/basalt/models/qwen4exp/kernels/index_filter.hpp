#pragma once
#include "basalt/models/qwen4exp/kernels/qsa_seg.hpp"
#include <cstdint>

namespace basalt::kernels {
struct IndexHint {
    unsigned* words = nullptr;     // 4 * bits words per 128-element hint, no row padding
    float* scale_error = nullptr;  // scale and conservative norm bound per key
    int* end = nullptr;            // count of complete, unchanged keys (map.ctl[13])
    int first = 0, capacity = 0;
    int bits = 8;
};
struct IndexHints {
    static constexpr int max_slots = 16;
    IndexHint slot[max_slots]{};
    const float *solo_keys=nullptr, *solo_dead=nullptr;
};
void index_build_hint(IndexHint, const float*, int, void*);
void index_filter_report(int);
bool index_scores(const IndexHints&, QsaSegTable, const float*, const int*, int, int,
                  const QsaShapes&, float*, int*, int, void*);
}
namespace basalt::core {
struct DiskIndex;
basalt::kernels::IndexHint index_hint(const DiskIndex*);
}
