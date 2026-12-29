#pragma once
#include <algorithm>
#include <cstring>
#include <fstream>
#include <vector>
#include "core/log.h"
#include "core/storage.h"
#include "kernel/disc.h"

namespace br::henry {
// henry01.bin section 171: P8 indices and palettes live in separate ranges.
inline void Shirt(const kernel::Disc& disc,const kernel::Disc::Entry& entry,uint64_t pos,void* out,uint32_t len) {
    if (entry.size!=2430592 || pos+len<=0x1ae300+0x40680 || !len) return;
    static const auto* target=disc.Find("data\\henry01.bin");
    if (&entry!=target) return;
    struct Map {
        uint32_t indices,palette,count;
        std::vector<uint8_t> bytes;
        Map(uint32_t at,uint32_t pal,uint32_t n,const char* name):indices(at),palette(pal),count(n) {
            std::ifstream file(storage::Paths().internal_dir/name,std::ios::binary|std::ios::ate);
            if (!file || file.tellg()!=n+1024) return;
            bytes.resize(n+1024);
            file.seekg(0);
            if (!file.read(reinterpret_cast<char*>(bytes.data()),bytes.size())) bytes.clear();
            else LOGI("studio: Henry clothing override ready: %s",name);
        }
    };
    static const Map maps[]={{0x40680,0x9f280,256*256,"sh4-shirt-0.p8"},
                             {0x50680,0x9f680,256*128,"sh4-shirt-1.p8"}};
    auto copy=[&](uint32_t offset,const uint8_t* data,uint32_t size) {
        uint64_t at=0x1ae300u+offset,start=std::max(pos,at),end=std::min(pos+len,at+size);
        if (end>start) std::memcpy(static_cast<uint8_t*>(out)+(start-pos),data+(start-at),end-start);
    };
    for (const auto& map:maps) if (!map.bytes.empty()) {
        copy(map.indices,map.bytes.data(),map.count);
        copy(map.palette,map.bytes.data()+map.count,1024);
    }
}
} // namespace br::henry
