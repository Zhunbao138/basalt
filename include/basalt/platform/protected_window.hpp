#pragma once
// Only accept bounded, unlinked regular files created by the server.
#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <fcntl.h>
#include <sys/stat.h>
#include <linux/fs.h>
#include <sys/sysmacros.h>
#include <sys/ioctl.h>
#include <unistd.h>
namespace kvwin {
inline constexpr uint64_t bytes = 10ull * 262144 * 1024;
inline uint64_t capacity() {
    const char* e=std::getenv("KV_ENDPOINT");
    const char* mul=std::getenv("BKV_WIDE");
    if (e && !std::strcmp(e,"tmpfile") && mul) {
        unsigned extra=0;
        const char* end=mul+std::strlen(mul);
        const auto result=std::from_chars(mul,end,extra);
        if (result.ec==std::errc{} && result.ptr==end && extra<=15) return (1ull+extra)*bytes;
        return 0;
    }
    return bytes;
}
inline bool fits(uint64_t off, uint64_t len) {
    const uint64_t limit = capacity();
    return len && len <= limit && off <= limit-len;
}
inline int inherited(int rank) {
    if(rank!=0 && rank!=1) return -1;
    const char *s=std::getenv(rank?"KV_CAP1":"KV_CAP0");
    int v=-1;
    if(!s || !*s) return -1;
    const char *e=s+std::strlen(s);
    auto x=std::from_chars(s,e,v);
    if(x.ec!=std::errc() || x.ptr!=e || v<3) return -1;
    return v;
}
inline bool same(const struct stat& a, const struct stat& b) {
    return a.st_dev==b.st_dev && a.st_ino==b.st_ino && a.st_rdev==b.st_rdev;
}
inline bool validate(int fd,int rank,std::string& err) {
    const char* mode=std::getenv("KV_ENDPOINT");
    struct stat st{}, mine{}, other{};
    int flags=fcntl(fd,F_GETFL);
    if(!mode || (rank!=0 && rank!=1) || fd<3 || flags<0 ||
       (flags&(O_ACCMODE|O_DIRECT|O_APPEND))!=(O_RDWR|O_DIRECT) ||
       fstat(fd,&st) || fstat(inherited(rank),&mine) || fstat(inherited(1-rank),&other) ||
       !same(mine,st) || same(mine,other)) {
        err="invalid, aliased or missing O_DIRECT rank capabilities"; return false;
    }
    if(!std::strcmp(mode,"tmpfile")) {
        if(capacity() && S_ISREG(st.st_mode) && st.st_nlink==0 && st.st_uid==getuid() &&
           st.st_size==off_t(capacity()) && (flags&O_TMPFILE)==O_TMPFILE) return true;
        err="expected an unnamed scratch file with fixed capacity"; return false;
    }
    err="KV scratch requires anonymous O_DIRECT files";
    return false;
}
} // namespace kvwin
