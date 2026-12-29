#pragma once
#include <stdint.h>
#ifndef __CUDACC__
#define MC_FN inline
#else
#define MC_FN __host__ __device__ __forceinline__
#endif
namespace mainnn {
constexpr int Capacity=51200, Levels=64, Buckets=10*16*8*16;
MC_FN int bucket(unsigned x) {
#ifdef __CUDA_ARCH__
    return x ? 32-__clz(x) : 0;
#else
    return x ? 32-__builtin_clz(x) : 0;
#endif
}
MC_FN int age(unsigned x){
    if(x<=7) return x;
    int y=bucket(x)+4;
    return y>15?15:y;
}
MC_FN unsigned observe(unsigned word, unsigned t) {
    unsigned gap=word ? bucket((t-(word>>8))&0xffffff) : 7;
    unsigned f=(word&15)+1;
    return (t<<8) | ((gap>=7?7:gap)<<4) | (f>15?15:f);
}
MC_FN int feature(unsigned word,int layer,unsigned t) {
    return ((layer*128+(word&127))*16)+age((t-(word>>8))&0xffffff);
}
// Codes never affect QSA choices. Score zero is reserved for empty slots.
MC_FN int priority(unsigned word,int layer,unsigned t,const uint8_t* lut,bool ram,int weight) {
    if(!word)return 1;
    int score=lut[feature(word,layer,t)];
    if (ram) score=score*weight/16;
    return 1+score;
}
}
#undef MC_FN
