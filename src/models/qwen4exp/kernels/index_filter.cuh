#include <cuda_fp16.h>
#include <math_constants.h>
// Optional conservative filter for the mapped tail of the QSA index.
// It affects only which FP32 dot products are loaded, never the KV format.
#include "basalt/models/qwen4exp/kernels/index_filter.hpp"
namespace basalt::kernels {
namespace {
constexpr int kFilterMaxRows=128, kFilterCap=2112;
__device__ int check_positions[kFilterMaxRows*kFilterCap];
__device__ unsigned long long filter_stats[7];
__device__ __forceinline__ float warp_total(float a) {
    #pragma unroll
    for(int k=16;k;k/=2) a+=__shfl_xor_sync(0xffffffffu,a,k);
    return a;
}
__device__ __forceinline__ float length2_4(float4 a) {
    return a.x*a.x+a.y*a.y+a.z*a.z+a.w*a.w;
}
// Six-bit keys have exactly the old 96 + 8 byte footprint. Eight groups
// of 16 components get their own 6-bit positive scale (2 exponent bits,
// 4 fraction bits). The other 16 bits store an upward-rounded error.
// Saturating the preview is safe: measure error AFTER scaling and clipping.
constexpr unsigned kScaleBias=122u<<4;
__device__ __forceinline__ float decode_scale(unsigned bits) {
    return __uint_as_float((bits+kScaleBias)<<19);
}
__device__ __forceinline__ float hint_error(IndexHint h,int j) {
    if (h.bits==6) {
        unsigned w=__float_as_uint(h.scale_error[2*j+1]);
        return __half2float(__ushort_as_half(static_cast<unsigned short>(w>>16)));
    }
    return h.scale_error[2*j+1];
}
__device__ __forceinline__ unsigned choose_scale(float m,const float (&v)[4]) {
    // The nearest peak-derived scale may clip the maximum. Try nearby
    // larger scales as well and minimize squared error across four lanes.
    const unsigned rough=(__float_as_uint(m/31.f)+0x40000u)>>19;
    const unsigned first=min(63u,max(rough,kScaleBias)-kScaleBias);
    float best=CUDART_INF_F;
    unsigned which=first;
    #pragma unroll
    for(unsigned i=0;i<4;++i) {
        const unsigned code=min(63u,first+i);
        const float s=decode_scale(code);
        float err=0;
        #pragma unroll
        for(int j=0;j<4;++j) {
            const int z=max(-31,min(31,__float2int_rn(v[j]/s)));
            const float r=v[j]-z*s;
            err+=r*r;
        }
        err+=__shfl_xor_sync(0xffffffffu,err,2);
        err+=__shfl_xor_sync(0xffffffffu,err,1);
        if(err<best){best=err;which=code;}
    }
    return which;
}
template<int Bits> __global__ void build_hint(IndexHint out,const float* keys,int end,bool joint) {
    const int lane=threadIdx.x%32;
    // Reuse the packed-index allocation for exact short keys while they
    // fit. No early host rescoring, extra allocation or numerical change.
    const bool exact=end>out.first && (end-out.first)*128<=(out.capacity-out.first)*(4*Bits) &&
                     (reinterpret_cast<uintptr_t>(out.words)%16)==0;
    if (!blockIdx.x && !threadIdx.x) {
        out.end[0]=exact?0:end;
        out.end[2]=exact?end:0;
    }
    for(int b=out.first+(blockIdx.x*blockDim.x+threadIdx.x)/32; b<end; b+=gridDim.x*blockDim.x/32) {
        const float4 x=reinterpret_cast<const float4*>(keys)[b*32+lane];
        if(exact) {
            reinterpret_cast<float4*>(out.words)[(b-out.first)*32+lane]=x;
            continue;
        }
        const float v[]={x.x,x.y,x.z,x.w};
        float m=0;
        #pragma unroll
        for(int j=0;j<4;j++) m=fmaxf(m,fabsf(v[j]));
        #pragma unroll
        for(int k=(Bits==6?2:16);k;k/=2) m=fmaxf(m,__shfl_xor_sync(0xffffffffu,m,k));
        constexpr int limit=(1<<(Bits-1))-1;
        unsigned code=0;
        if constexpr(Bits==6)code=choose_scale(m,v);
        const float scale=Bits==6?decode_scale(code):fmaxf(m/float(limit),1.e-20f);
        unsigned high=0;
        float e=0; unsigned w=0;
        #pragma unroll
        for(int j=0;j<4;j++){
            const int q=max(-limit,min(limit,__float2int_rn(v[j]/scale)));
            if constexpr(Bits==12)high|=((unsigned(q)>>8)&15)<<(4*j);
            constexpr int low=Bits<8?Bits:8;
            w|=(unsigned(q)&((1u<<low)-1))<<(low*j);
            const float r=v[j]-q*scale;
            e+=r*r;
        }
        unsigned* p=out.words+(b-out.first)*(4*Bits);
        if constexpr(Bits<8) {
            // A full warp produces 32 consecutive groups of 4*Bits bits.
            // For 24/28-bit groups a word straddles at most two groups.
            static_assert(Bits==6 || Bits==7);
            constexpr int width=4*Bits;
            const int src=lane*32/width, shift=lane*32%width;
            const unsigned lo=__shfl_sync(0xffffffffu,w,src&31);
            const unsigned hi=__shfl_sync(0xffffffffu,w,(src+1)&31);
            if(lane<width) p[lane]=(lo>>shift)|(hi<<(width-shift));
        } else {
            p[lane]=w;
            if constexpr(Bits==12) reinterpret_cast<unsigned short*>(p+32)[lane]=static_cast<unsigned short>(high);
        }
        // Cauchy-Schwarz controls the error for each query head. The
        // additional norm term covers FP32 dot and reduction rounding.
        const float round=0.0001f*sqrtf(warp_total(length2_4(x)))+1.e-5f;
        const float err=1.01f*sqrtf(warp_total(e))+(joint?(Bits==6?4.f:2.f):1.f)*round;
        if constexpr(Bits==6) {
            unsigned sc=code<<(((lane>>2)&3)*6);
            sc|=__shfl_xor_sync(0xffffffffu,sc,4);
            sc|=__shfl_xor_sync(0xffffffffu,sc,8);
            const unsigned hi=__shfl_sync(0xffffffffu,sc,16);
            const bool unsafe=__any_sync(0xffffffffu,!isfinite(err) || !(m<1.e5f));
            if(!lane) {
                const unsigned up=__half_as_ushort(__float2half_ru(unsafe?CUDART_INF_F:err));
                out.scale_error[2*(b-out.first)]=__uint_as_float(sc|(hi<<24));
                out.scale_error[2*(b-out.first)+1]=__uint_as_float((hi>>8)|(up<<16));
            }
        } else if (!lane) {
            out.scale_error[2*(b-out.first)]=scale;
            out.scale_error[2*(b-out.first)+1]=(isfinite(err) && m<1.e5f) ? err : CUDART_INF_F;
        }
    }
}
__device__ __forceinline__ float hint_score(const float4 (&q)[4],float4 key,int lane) {
    float x[4];
    #pragma unroll
    for(int h=0;h<4;++h){
        const float4 v=q[h];
        x[h]=key.x*v.x + key.y*v.y + key.z*v.z + key.w*v.w;
    }
    // Same butterfly and ReLU/head summation as score_seg_run.
    XorTree<4,16>::run(x,lane);
    float a=x[0]>0.f?x[0]:0.f;
    const float b=__shfl_down_sync(0xffffffffu,a,8),c=__shfl_down_sync(0xffffffffu,a,16),
                d=__shfl_down_sync(0xffffffffu,a,24);
    return ((a+b)+c)+d;
}
__device__ __forceinline__ float4 unpack_index(unsigned w,float scale){
    return make_float4(int(int8_t(w))*scale,int(int8_t(w>>8))*scale,
                       int(int8_t(w>>16))*scale,int(int8_t(w>>24))*scale);
}
// All lanes participate. Only the compact prefix reads the row from
// memory. The last lane may safely wrap because its high bits are masked.
template<int Bits>
__device__ __forceinline__ float4 load_hint(IndexHint h,int j,int lane) {
    constexpr int width=4*Bits;
    const unsigned* p=h.words+j*width;
    float scale;
    if constexpr(Bits==6) {
        const unsigned lo=__float_as_uint(h.scale_error[j*2]);
        const unsigned hi=__float_as_uint(h.scale_error[j*2+1]);
        const unsigned bits=lane<16?lo:__funnelshift_r(lo,hi,24);
        scale=decode_scale((bits>>(((lane>>2)&3)*6))&63u);
    } else scale=h.scale_error[j*2];
    if constexpr(Bits<8) {
        const unsigned word=lane<width?p[lane]:0;
        const int bit=lane*width;
        const unsigned lo=__shfl_sync(0xffffffffu,word,bit/32);
        const unsigned hi=__shfl_sync(0xffffffffu,word,(bit/32+1)&31);
        const unsigned z=__funnelshift_r(lo,hi,bit%32);
        auto deq=[=](int i) {
            return (int((z>>(Bits*i))<<(32-Bits))>>(32-Bits))*scale;
        };
        return make_float4(deq(0),deq(1),deq(2),deq(3));
    } else if constexpr(Bits==12) {
        const unsigned lo=p[lane], hi=reinterpret_cast<const unsigned short*>(p+32)[lane];
        auto deq=[=](int i) {
            const unsigned z=((lo>>(i*8))&255u)|(((hi>>(i*4))&15u)<<8);
            return (int(z<<20)>>20)*scale;
        };
        return make_float4(deq(0),deq(1),deq(2),deq(3));
    } else return unpack_index(p[lane],scale);
}
// A score is nonnegative. During the two refinement launches only, the
// sign bit (including -0) denotes an already exact score in the same buffer.
enum class RefinePass { single, seed, finish };

// 128 bins per factor of two. The coarse bucket edge is always rounded
// DOWN. Rank whole 8-bin groups first, then inspect at most eight counts.
constexpr int kFineBins=4096, kFineBias=115*128;
// Reuse the not-yet-live top-k output for per-query bins of exact keys.
// Center the bins on the approximate pivot, with an overflow bin at
// either end. Counts below bin 1 never support a positive cutoff.
constexpr int kExactBins=1024, kExactShift=13;
__device__ __forceinline__ int pivot_bin(float s) {
    return int(__float_as_uint(s)>>kExactShift);
}
__device__ __forceinline__ int higher_groups(int v) {
    #pragma unroll
    for(int offset=1;offset<32;offset*=2) {
        const int other=__shfl_down_sync(0xffffffffu,v,offset);
        if(int(threadIdx.x%32)+offset<32)v+=other;
    }
    return v;
}
template<int Items> __device__ __forceinline__ int fine_bin(int* hist,int* warp_sums,int need) {
    const int t=threadIdx.x, warp=t/32, lane=t%32;
    int total=0;
    #pragma unroll
    for(int i=0;i<Items;++i)total+=hist[Items*t+i];
    int through=higher_groups(total);
    if(!lane)warp_sums[warp]=through;
    __syncthreads();
    if(!warp) {
        const int higher=higher_groups(lane<15?warp_sums[lane+1]:0);
        __syncwarp();
        if(lane<16)warp_sums[lane]=higher;
    }
    __syncthreads();
    need-=warp_sums[warp]+through-total;
    if(need>0 && need<=total) {
        #pragma unroll
        for(int i=Items-1;i>=0;--i)if((need-=hist[Items*t+i])<=0)return Items*t+i;
    }
    return -1;
}

#include "index_pack.cuh"
template<int Bits> __global__ void hint_scores(IndexHints hints,QsaSegTable tab,const float* queries,const int* steps,
                             int pitch,float* out) {
    const int row=blockIdx.y;
    const int slot=tab.rows?tab.rows[row].slot:0;
    const int* step=steps+row*kStepCount;
    if (slot<0 || step[kStepNKv]<=step[kStepWidth]) return;
    const float* pooled=tab.slots?tab.slots[slot].pooled:hints.solo_keys;
    const IndexHint h=hints.slot[slot];
    const int nb=step[kStepNBid], end=min(nb,*h.end);
    int b=blockIdx.x*(blockDim.x/32)+threadIdx.x/32, lane=threadIdx.x%32;
    if (b>nb) return;
    float4 q[4];
    #pragma unroll
    for(int i=0;i<4;i++)q[i]=reinterpret_cast<const float4*>(queries)[(row*4+i)*32+lane];
    for(; b<=nb; b+=gridDim.x*(blockDim.x/32)){
        float4 key;
        if (b>=h.first && b<min(nb,h.end[2])) {
            key=reinterpret_cast<const float4*>(h.words)[(b-h.first)*32+lane];
        } else if (b>=h.first && b<end) {
            key=load_hint<Bits>(h,b-h.first,lane);
        } else {
            const auto* p=b==nb?(tab.slots?tab.slots[slot].dead:hints.solo_dead):pooled+int64_t(b)*128;
            key=reinterpret_cast<const float4*>(p)[lane];
        }
        float sc=hint_score(q,key,lane);
        if (!lane) {
            if(b==nb && (step[kStepNKv]&3))sc+=1.e9f;
            out[int64_t(row)*pitch+b]=sc;
        }
    }
}
// At least ceil(width/4)+1 full blocks must have lower bounds above
// the cutoff. A block below it cannot supply any of the selected cells.
// Buckets round toward zero. Missing confidence simply reads more FP32.
template<bool Joint,bool seed=false> __global__ void hint_cut(IndexHints hints,QsaSegTable tab,const float* queries,const int* steps,
                         int pitch,const float* scores,float2* cuts) {
    const int row=blockIdx.x, t=threadIdx.x;
    const int slot=tab.rows?tab.rows[row].slot:0;
    const int* step=steps+row*kStepCount;
    if (slot<0 || step[kStepNKv]<=step[kStepWidth]) return;
    const int nb=step[kStepNBid];
    const auto h=hints.slot[slot];
    const int end=min(nb,*h.end);
    if(end<=h.first) return;
    constexpr bool fine=seed;
    __shared__ int hist[fine?kFineBins:512];
    __shared__ int sums[16], bucket;
    if constexpr(fine) {
        for(int i=t;i<kFineBins;i+=512)hist[i]=0;
        int* bins=reinterpret_cast<int*>(cuts+gridDim.x)+row*kExactBins;
        for(int i=t;i<kExactBins;i+=512)bins[i]=0;
        if(!t)bucket=0;
    } else hist[t]=0;
    __shared__ float norm, heads[16];
    if (t<32) {
        float z=0;
        #pragma unroll
        for(int i=0;i<4;i++) {
            const float4 v=reinterpret_cast<const float4*>(queries)[(row*4+i)*32+t];
            z+=sqrtf(warp_total(length2_4(v)));
        }
        if(!t)norm=(isfinite(z) && z<1.e6f)?1.01f*z+1.e-5f:CUDART_INF_F;
    } else if constexpr(Joint) {
        // sum_h ReLU(q_h . k) = max_A (sum_{h in A} q_h) . k.
        // The largest of the 15 subset norms bounds the effect of the
        // quantization residual on the whole score. Every singleton is
        // included, hence the maximum is at least the triangle bound / 4.
        // Six-bit keys multiply the rounding term by 4 accordingly. For
        // the other formats keep the existing factor 2 and half floor.
        const int subset=t/32, lane=t%32;
        float4 a=make_float4(0.f,0.f,0.f,0.f);
        #pragma unroll
        for(int i=0;i<4;i++)if(subset&(1<<i)) {
            const auto v=reinterpret_cast<const float4*>(queries)[(row*4+i)*32+lane];
            a.x+=v.x;a.y+=v.y;a.z+=v.z;a.w+=v.w;
        }
        const float m=warp_total(length2_4(a));
        if(!lane)heads[subset]=m;
    }
    __syncthreads();
    if constexpr(Joint) {
        if(!t && isfinite(norm)) {
            float best=0.f;
            #pragma unroll
            for(int i=1;i<16;++i)best=fmaxf(best,heads[i]);
            norm=fminf(norm,fmaxf(norm*(h.bits==6?0.25f:0.5f),1.012f*sqrtf(best)+1.e-5f));
        }
        __syncthreads();
    }
    constexpr int base=fine?kFineBias:120*32, shift=fine?16:18;
    for (int b=(seed?h.first:0)+t;b<(seed?end:nb);b+=512) {
        const float score=scores[int64_t(row)*pitch+b];
        float low=score;
        if constexpr(!seed) {
            const float del=b>=h.first && b<end ?
                hint_error(h,b-h.first)*norm+1.e-4f:0.f;
            low=score-del;
        }
        if (low>0 && isfinite(low)) {
            const int bin=min(fine?kFineBins-1:511,max(0,int(__float_as_uint(low)>>shift)-base));
            atomicAdd(&hist[bin],1);
        }
    }
    __syncthreads();
    int need=(step[kStepWidth]+3)/4+1;
    // A small margin keeps the exact cutoff stable even if neighboring
    // scores swap order. Within a pack, the extra exact keys are reused.
    if constexpr(seed)need+=need/16;
    if constexpr(fine) {
        const int hit=fine_bin<8>(hist,sums,need);
        if(hit>=0)bucket=hit;
        __syncthreads();
    }
    if(!t) {
        int b;
        if constexpr(fine)b=bucket;
        else {
            b=511;
            while(b>0 && (need-=hist[b])>0)--b;
        }
        cuts[row]=make_float2(b?__uint_as_float(unsigned(b+base)<<shift):0.f,norm);
        atomicAdd(filter_stats+0,1ULL);
        atomicAdd(filter_stats+1,(unsigned long long)(end-h.first));
        if(!seed && !b)atomicAdd(filter_stats+3,1ULL);
    }
}
// Only exact, complete keys may vote. At least ceil(width/4)+1 have
// scores >= the returned value even if the seed estimate was poor.
// Fewer votes, no positive bucket, or bad inputs give zero (keep all).
__global__ void exact_cut(IndexHints hints,QsaSegTable tab,const int* steps,float2* cuts) {
    const int row=blockIdx.x,t=threadIdx.x;
    const int slot=tab.rows?tab.rows[row].slot:0;
    const int* step=steps+row*kStepCount;
    if(slot<0 || step[kStepNKv]<=step[kStepWidth])return;
    const auto h=hints.slot[slot];
    if(min(step[kStepNBid],*h.end)<=h.first)return;
    __shared__ int hist[kExactBins],sums[16],bucket;
    const int* bins=reinterpret_cast<const int*>(cuts+gridDim.x)+row*kExactBins;
    for(int i=t;i<kExactBins;i+=512)hist[i]=bins[i];
    if(!t)bucket=0;
    __syncthreads();
    const int hit=fine_bin<2>(hist,sums,(step[kStepWidth]+3)/4+1);
    if(hit>=0)bucket=hit;
    __syncthreads();
    if(!t) {
        const int bin=pivot_bin(cuts[row].x)-kExactBins/2+bucket;
        const bool valid=bucket>0 && bin>0;
        cuts[row].x=valid?__uint_as_float(unsigned(bin)<<kExactShift):0.f;
        if(!valid)atomicAdd(filter_stats+3,1ULL);
    }
}
__global__ void exact_candidates(IndexHints hints,QsaSegTable tab,const float* queries,const int* steps,
                                 int pitch,float* out,const float2* cuts) {
    const int row=blockIdx.y;
    const int slot=tab.rows?tab.rows[row].slot:0;
    const int* step=steps+row*kStepCount;
    if (slot<0 || step[kStepNKv]<=step[kStepWidth]) return;
    const auto h=hints.slot[slot];
    const int end=min(step[kStepNBid],*h.end);
    if (end<=h.first) return;
    const float* pooled=tab.slots?tab.slots[slot].pooled:hints.solo_keys;
    const float2 cut=cuts[row];
    const int lane=threadIdx.x%32;
    float4 q[4];
    #pragma unroll
    for(int i=0;i<4;i++)q[i]=reinterpret_cast<const float4*>(queries)[(row*4+i)*32+lane];
    auto* scores=out+int64_t(row)*pitch;
    int done=0;
    for(int k=h.first+blockIdx.x*blockDim.x+(threadIdx.x/32)*32;k<end;k+=gridDim.x*blockDim.x){
        const int b=k+lane;
        bool keep=false;
        if (b<end) {
            const float e=hint_error(h,b-h.first)*cut.y+1.e-4f;
            float up=scores[b]+e;
            keep=!(up<cut.x) || !isfinite(up);
            if(!keep)scores[b]=0.f;
        }
        unsigned mask=__ballot_sync(0xffffffffu,keep);
        done+=__popc(mask);
        for(;mask;mask&=mask-1) {
            const int i=k+__ffs(mask)-1;
            auto key=reinterpret_cast<const float4*>(pooled+int64_t(i)*128)[lane];
            float sc=hint_score(q,key,lane);
            if(!lane)scores[i]=sc;
        }
    }
    if (!lane && done)atomicAdd(filter_stats+2,(unsigned long long)done);
}
__global__ void compare_positions(QsaSegTable t,const int* steps,const int* ret,int cap) {
    const int q=blockIdx.x;
    if(t.rows && t.rows[q].slot<0) return;
    const int width=steps[q*kStepCount+kStepWidth];
    for(int i=threadIdx.x;i<width;i+=blockDim.x)
        if(check_positions[q*cap+i]!=ret[q*cap+i])atomicAdd(filter_stats+5,1ULL);
    if(!threadIdx.x)atomicAdd(filter_stats+4,(unsigned long long)width);
}
}
void index_build_hint(IndexHint out,const float* keys,int n,void* stream) {
    if (!out.words) return;
    const char* flag=std::getenv("BKV_JOINT_BOUND");
    const bool joint=flag && *flag=='1';
    switch(out.bits) {
        case 6: build_hint<6><<<256,256,0,static_cast<cudaStream_t>(stream)>>>(out,keys,std::min(n,out.capacity),joint); break;
        case 7: build_hint<7><<<256,256,0,static_cast<cudaStream_t>(stream)>>>(out,keys,std::min(n,out.capacity),joint); break;
        case 12: build_hint<12><<<256,256,0,static_cast<cudaStream_t>(stream)>>>(out,keys,std::min(n,out.capacity),joint); break;
        default: build_hint<8><<<256,256,0,static_cast<cudaStream_t>(stream)>>>(out,keys,std::min(n,out.capacity),joint); break;
    }
}
bool index_scores(const IndexHints& hints,QsaSegTable table,const float* q,const int* steps,int n,int pitch,
                  const QsaShapes& s,float* scores,int* ids,int cap,void* stream) {
    if (n<1 || n>kFilterMaxRows || cap>kFilterCap || s.idx_n_head!=4 || s.idx_dim!=128 || s.idx_block!=4 ||
        !hints.slot[0].words) return false;
    auto cs=static_cast<cudaStream_t>(stream);
    auto* cuts=reinterpret_cast<float2*>(ids);
    const char* value=std::getenv("BKV_PACKED");
    const int pack=value && *value?std::atoi(value):0;
    const bool supports=!table.rows || (table.slots && table.segs && table.n_seg>0);
    const int groups=table.segs?table.n_seg:1;
    if((pack&1) && supports) {
        const dim3 grid(n<=8?1536:512,groups);
        switch(hints.slot[0].bits) {
            case 6: packed_scores<6><<<grid,128,0,cs>>>(hints,table,q,steps,pitch,scores,n); break;
            case 7: packed_scores<7><<<grid,128,0,cs>>>(hints,table,q,steps,pitch,scores,n); break;
            case 12: packed_scores<12><<<grid,128,0,cs>>>(hints,table,q,steps,pitch,scores,n); break;
            default: packed_scores<8><<<grid,128,0,cs>>>(hints,table,q,steps,pitch,scores,n); break;
        }
    } else {
        const auto grid=dim3(n<=4?1024:384,n);
        switch(hints.slot[0].bits) {
            case 6: hint_scores<6><<<grid,128,0,cs>>>(hints,table,q,steps,pitch,scores); break;
            case 7: hint_scores<7><<<grid,128,0,cs>>>(hints,table,q,steps,pitch,scores); break;
            case 12: hint_scores<12><<<grid,128,0,cs>>>(hints,table,q,steps,pitch,scores); break;
            default: hint_scores<8><<<grid,128,0,cs>>>(hints,table,q,steps,pitch,scores); break;
        }
    }
    const char* joint=std::getenv("BKV_JOINT_BOUND");
    const dim3 refine_grid(n<=8?384:160,groups);
    if(cap>=kExactBins+2 && hints.slot[0].bits==6 && (pack&2) && supports && joint && *joint=='1') {
        // The first threshold is only a work scheduling hint. Never discard
        // on this pass. Exact scores near the boundary tighten the certified
        // lower cutoff on the second pass. Only that pass may reject a row.
        hint_cut<true,true><<<n,512,0,cs>>>(hints,table,q,steps,pitch,scores,cuts);
        packed_candidates<RefinePass::seed><<<refine_grid,128,0,cs>>>(hints,table,q,steps,pitch,scores,cuts,n);
        exact_cut<<<n,512,0,cs>>>(hints,table,steps,cuts);
        packed_candidates<RefinePass::finish><<<refine_grid,128,0,cs>>>(hints,table,q,steps,pitch,scores,cuts,n);
    } else {
        if(joint && *joint=='1')hint_cut<true><<<n,512,0,cs>>>(hints,table,q,steps,pitch,scores,cuts);
        else hint_cut<false><<<n,512,0,cs>>>(hints,table,q,steps,pitch,scores,cuts);
        if((pack&2) && supports)
            packed_candidates<RefinePass::single><<<refine_grid,128,0,cs>>>(hints,table,q,steps,pitch,scores,cuts,n);
        else
            exact_candidates<<<dim3(128,n),128,0,cs>>>(hints,table,q,steps,pitch,scores,cuts);
    }
    if (cudaGetLastError()!=cudaSuccess) {basalt::log::error("basalt","index filter launch failed");std::abort();}
    if (const char* check=std::getenv("BKV_FILTER_CHECK");check && *check=='1') {
        int *trial=nullptr;
        if(cudaGetSymbolAddress(reinterpret_cast<void**>(&trial),check_positions)!=cudaSuccess)std::abort();
        qsa_block_topk(scores,steps,n,pitch,cap,s,trial,cs);
        if (table.rows) qsa_block_scores_seg(table,q,steps,n,pitch,s,scores,cs,true);
        else qsa_block_scores(hints.solo_keys,128,hints.solo_dead,q,steps,n,pitch,s,scores,cs,-1,true);
        qsa_block_topk(scores,steps,n,pitch,cap,s,ids,cs);
        compare_positions<<<n,256,0,cs>>>(table,steps,ids,cap);
    }
    return true;
}
void index_filter_report(int rank) {
    unsigned long long v[7]{};
    if (cudaMemcpyFromSymbol(v,filter_stats,sizeof(v))!=cudaSuccess) return;
    std::fprintf(stderr,"INDEX_FILTER rank=%d rows=%llu eligible=%llu rescored=%llu zero_cut=%llu checked_ids=%llu wrong=%llu fp32_fetches=%llu\n",
                 rank,v[0],v[1],v[2],v[3],v[4],v[5],v[6]?v[6]:v[2]);
}
}
