#pragma once
#include "basalt/models/qwen4exp/kernels/index_filter.hpp"
#include "basalt/models/qwen4exp/kernels/kv_disk.hpp"
namespace basalt::kernels {
struct TpCandidates {
    unsigned hist[2*256];
    int ctl[16];
    int ids[64];
    int base, position, rows;
    // Per-session, per-QSA-layer quality. Decoding a new sequence or
    // moving to another region reopens the prediction window.
    int sent[10], hits[10], start[10], previous[10];
    unsigned char scores[2*65536];
};
struct TpPredict {
    IndexHints hints;
    TpCandidates* candidates[16]{};
    int first[16]{};
    const volatile int64_t* flushed[16]{};
    int layer;
    QsaSegTable seg;
};
void tp_select_early(const TpPredict&, int slots, const float* query, const int* steps, int k, void*);
void tp_read_early(const KvStreamMap*,const KvDiskDev*,const IndexHints&,int count,int layer,
                   QsaSegTable,const float*,const int*,int,void*);
}
