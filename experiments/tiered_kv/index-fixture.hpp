#pragma once
// Compare the actual GPU selection kernels to the stock FP32 scorer and
// top-k collector. Exercise disjoint slots, padded segments, short inputs,
// tail queries, incomplete groups, equal scores and adversarial cancellation.
#include "basalt/models/qwen4exp/kernels/index_filter.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_select.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <vector>
#include <random>
using namespace basalt::kernels;
#define CU(expr) do{auto z=(expr);if(z!=cudaSuccess){std::fprintf(stderr,"line %d %s\n",__LINE__,cudaGetErrorString(z));std::exit(2);}}while(0)
template<class T> struct Array {
    std::vector<T> v;
    T* ptr=nullptr;
    explicit Array(int n):v(n) { CU(cudaMalloc(&ptr,v.size()*sizeof(T))); }
    void send(){CU(cudaMemcpy(ptr,v.data(),v.size()*sizeof(T),cudaMemcpyHostToDevice));}
    void sync(){CU(cudaMemcpy(v.data(),ptr,v.size()*sizeof(T),cudaMemcpyDeviceToHost));}
    ~Array(){CU(cudaFree(ptr));}
};
