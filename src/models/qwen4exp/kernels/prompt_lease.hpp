#pragma once
#include "prompt_pages.hpp"
#include <algorithm>

namespace basalt::kernels {
// Monotone logical addresses disambiguate wrap and slot reuse. The GPU
// sees only non-overwritten intervals, clipped separately for each layer.
// Eviction affects an optional copy. SSD backing remains authoritative.
struct PromptLease {
    using P=PromptPages;
    struct Entry {
        const void* owner{};
        uint64_t start{};
        int end[P::layers]{};
    };
    Entry items[P::slots]{};
    int capacity=65536;
    int writer=-1;
    uint64_t cursor=0, switches=0;
    int first(const Entry& x)const {
        uint64_t age=cursor-x.start;
        if(age<=uint64_t(capacity))return 0;
        return int(std::min<uint64_t>(capacity,age-capacity));
    }
    void release(const void* key) {
        for(int i=0;i<P::slots;++i)if(items[i].owner==key) {
            items[i]={};
            if(writer==i)writer=-1;
        }
    }
    int find(const void* key)const {
        if(key)for(int i=0;i<P::slots;++i)if(items[i].owner==key)return i;
        return -1;
    }
    void trim(const void* key,int l,int64_t limit) {
        const int id=find(key);
        if(id>=0 && l>=0 && l<P::layers && limit>=0)
            items[id].end[l]=int(std::min<int64_t>(items[id].end[l],limit));
    }
    bool covers(const void* key,int l,int64_t blocks) const {
        const int id=find(key);
        return id>=0 && l>=0 && l<P::layers && blocks>0 &&
               blocks<=items[id].end[l] && !first(items[id]);
    }
    int append(const void* key,int id,int l,int b,int n) {
        if(!key || unsigned(id)>=P::slots || unsigned(l)>=P::layers ||
           b<0 || n<=0 || n>capacity || b>capacity-n)return -1;
        auto& e=items[id];
        if(!b && !l) {
            if(cursor>UINT64_MAX-capacity) { const int saved=capacity; *this={}; capacity=saved; }
            release(key);
            e=Entry{key,cursor,{}};
            writer=id;++switches;
        }
        if(e.owner!=key || writer!=id || b>e.end[l])return -1;
        e.end[l]=b+n;
        cursor=std::max(cursor,e.start+b+n);
        return int((e.start+b)%capacity);
    }
    int offset(const void* key)const {
        int id=find(key);
        return id<0?-1:int(items[id].start%capacity);
    }
    void export_ranges(P& out,int bands=0)const {
        out.bands=bands;
        for(int i=0;i<P::slots;++i) {
            const auto& x=items[i];
            auto& r=out.slot[i];
            r={};
            if(!x.owner)continue;
            r.first=first(x);
            r.start=int(x.start%capacity);
            for(int l=0;l<P::layers;++l)r.end[l]=(l<bands || x.end[l]>r.first)?x.end[l]:0;
        }
    }
};
}
