#pragma once
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>
#include "core/log.h"
#include "core/storage.h"

namespace br::heather {
// Read-only overlay for chrpl.arc entries 47 and 51 (default Heather).
// A read can start or stop anywhere within the header, geometry or atlas.
struct Patch {
    struct Model {
        uint32_t at, size, count;
        std::vector<uint8_t> body;
    } models[2]{};
    std::vector<uint8_t> atlas;
    bool ready=false;

    explicit Patch(const std::filesystem::path& path) {
        std::ifstream in(path,std::ios::binary);
        auto word=[&]() {
            uint32_t v=0;
            in.read(reinterpret_cast<char*>(&v),4);
            return __builtin_bswap32(v);
        };
        if (word()!=0x53484d31) return;
        for (auto& m:models) {
            m.at=word(); m.size=word(); m.count=word();
            uint32_t len=word();
            bool first=&m==models;
            if (m.at!=(first?0xf9299cu:0x239520cu) || m.size!=(first?0x502070u:0x501d50u) ||
                !m.count || m.count>55 || !len || len>m.size-0x440200-0x178b0) return;
            m.body.resize(len);
            if (!in.read(reinterpret_cast<char*>(m.body.data()),len)) return;
        }
        atlas.resize(512*512*4);
        ready=in.read(reinterpret_cast<char*>(atlas.data()),atlas.size()) && in.peek()==EOF;
    }

    bool apply(uint64_t offset,void* dest,size_t n) const {
        if (!ready || !n) return false;
        bool hit=false;
        auto copy=[&](uint64_t at,const void* data,size_t len) {
            uint64_t start=std::max(offset,at), end=std::min(offset+n,at+len);
            if (end<=start) return;
            std::memcpy(static_cast<uint8_t*>(dest)+(start-offset),
                        static_cast<const uint8_t*>(data)+(start-at),end-start);
            hit=true;
        };
        for (const auto& m:models) {
            const uint32_t zero=0;
            copy(m.at+0x80,&m.count,4);
            copy(m.at+0x88,&zero,4);
            copy(m.at+0x178b0,m.body.data(),m.body.size());
            copy(m.at+m.size-0x440200+0x80,atlas.data(),atlas.size());
        }
        return hit;
    }
};

inline void Overlay(FILE* file,void* dest,size_t n) {
    static const Patch patch(storage::Paths().internal_dir/"sh3-heather.mod");
    if (!patch.ready) return;
    long end=std::ftell(file);
    if (end<0 || uint64_t(end)<n) return;
    if (patch.apply(uint64_t(end)-n,dest,n)) {
        LOG_FIRST(8,"studio: Heather archive overlay offset=%llx bytes=%zu",
                  static_cast<unsigned long long>(end)-n,n);
    }
}
}  // namespace br::heather
