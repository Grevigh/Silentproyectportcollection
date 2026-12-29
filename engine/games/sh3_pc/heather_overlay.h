#pragma once
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>
#include "core/log.h"
#include "core/storage.h"

namespace br::heather {
// Read-only overlays for default Heather and the extra outfit textures.
// A read can start or stop anywhere within the header, geometry or atlas.
struct Patch {
    struct Model {
        uint32_t at, size, count;
        std::vector<uint8_t> body;
    } models[2]{};
    std::vector<uint8_t> atlas, maps[4];
    struct Outfit { uint32_t first, second; std::vector<uint8_t> pixels; };
    std::vector<Outfit> outfits;
    static constexpr uint32_t offsets[]={0x80,0x100100,0x200180,0x400200};
    bool ready=false;

    explicit Patch(const std::filesystem::path& path) {
        loadModel(path);
        // Map 2 absolute pixel offsets in both copies of each costume,
        // ordered like StudioHeather.OUTFITS. Load only installed maps.
        constexpr uint32_t locations[][2]={
            {0x165694c,0x2a58bac},{0x1b5203c,0x2f5402c},{0x205510c,0x34523bc},
            {0x394daec,0x573237c},{0x3e4921c,0x6128f4c},{0x434494c,0x6b1fb1c},
            {0x484007c,0x75166ec},{0x4d3b7ac,0x7a11b8c},{0x5236edc,0x7f0d02c},
            {0x5c2daac,0x84084cc},{0x662467c,0x890396c},{0x701b24c,0x8dfee0c},
            {0x92fa2ac,0x97f59dc}
        };
        int slot=4;
        for (const auto& pair:locations) {
            auto name="sh3-heather-"+std::to_string(slot++)+".bgra";
            std::ifstream file(path.parent_path()/name,std::ios::binary|std::ios::ate);
            if (!file || file.tellg()!=0x100000) continue;
            Outfit outfit{pair[0],pair[1],std::vector<uint8_t>(0x100000)};
            file.seekg(0);
            if (file.read(reinterpret_cast<char*>(outfit.pixels.data()),0x100000)) outfits.push_back(std::move(outfit));
        }
        if (ready) return; // Custom meshes have their own atlas and UV layout.
        constexpr uint32_t sizes[]={0x100000,0x100000,0x200000,0x40000};
        for (int i=0;i<4;i++) {
            auto name="sh3-heather-"+std::to_string(i)+".bgra";
            std::ifstream file(path.parent_path()/name,std::ios::binary|std::ios::ate);
            if (!file || file.tellg()!=sizes[i]) continue;
            file.seekg(0); maps[i].resize(sizes[i]);
            if (!file.read(reinterpret_cast<char*>(maps[i].data()),sizes[i])) maps[i].clear();
            else ready=true;
        }
        if (ready || !outfits.empty()) {
            ready=true;
            models[0].at=0xf9299c; models[0].size=0x502070;
            models[1].at=0x239520c; models[1].size=0x501d50;
            atlas.clear();
        }
    }

    void loadModel(const std::filesystem::path& path) {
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
        for (const auto& outfit:outfits) {
            copy(outfit.first,outfit.pixels.data(),outfit.pixels.size());
            copy(outfit.second,outfit.pixels.data(),outfit.pixels.size());
        }
        for (const auto& m:models) {
            if (atlas.empty()) {
                for (int i=0;i<4;i++) if (!maps[i].empty())
                    copy(m.at+m.size-0x440200+offsets[i],maps[i].data(),maps[i].size());
                continue;
            }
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
