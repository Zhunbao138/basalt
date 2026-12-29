#pragma once
#include "gpu_ring.cuh"

// One 1 MiB wave at a time. The GPU builds up to eight 128 KiB requests.
// The preceding stage kernel has already packed the exact payload in the
// same CUDA stream. No CPU iteration over descriptors or per-I/O syscall.
__global__ void kv_commit_wave(GpuRing r,uint64_t base,int pages) {
    __shared__ uint64_t off[8];
    __shared__ int pos[9];
    int t=threadIdx.x, n=(pages+127)/128;
    if(pages<=0 || pages>1024 || r.op!=5 || base>r.capacity ||
       uint64_t(pages)*1024>r.capacity-base) {
        if(!t)atomicCAS(r.error,0,-ERANGE);
        return;
    }
    if(t<n){pos[t]=t*128;off[t]=base+uint64_t(t)*131072;}
    if(t==n)pos[t]=pages;
    __syncthreads();
    if(!gpu_ring_issue(r,off,n,pos)) gpu_ring_finish(r,pos);
}
