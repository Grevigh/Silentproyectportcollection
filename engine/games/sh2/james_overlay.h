#pragma once
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <vector>
#include "core/log.h"
#include "core/storage.h"
#include "kernel/disc.h"

namespace br::james {
// All offsets are for the retail Restless Dreams gameplay model. Never edit the ISO.
using Bytes=std::vector<uint8_t>;
template<class T> inline T get(const Bytes& b,size_t at) {
    T value; std::memcpy(&value,b.data()+at,sizeof(value)); return value;
}
template<class T> inline void put(Bytes& b,size_t at,T value) {
    std::memcpy(b.data()+at,&value,sizeof(value));
}

// Opaque BC3 atlas, linear 4x4 blocks. Pick the extrema along the channel
// with the largest range and fit each pixel to the closest palette colour.
inline void encode(const Bytes& src,size_t start,Bytes& mdl,size_t dst=0xf8e00) {
    for (int y=0;y<512;y+=4) for (int x=0;x<512;x+=4) {
        int rgb[16][3], lo[3]={}, hi[3]={};
        for (int i=0;i<16;i++) for (int c=0;c<3;c++) {
            rgb[i][c]=src[start+4*((y+i/4)*512+x+i%4)+c];
            if (rgb[i][c]<rgb[lo[c]][c]) lo[c]=i;
            if (rgb[i][c]>rgb[hi[c]][c]) hi[c]=i;
        }
        auto span=[&](int c){return rgb[hi[c]][c]-rgb[lo[c]][c];};
        int axis=span(0)>span(1)?0:1;
        if (span(2)>span(axis)) axis=2;
        auto colour=[&](int i){return uint16_t((rgb[i][2]>>3)<<11 | (rgb[i][1]>>2)<<5 | (rgb[i][0]>>3));};
        int a=hi[axis],b=lo[axis];
        if (colour(a)<colour(b)) std::swap(a,b);
        put(mdl,dst,uint64_t(65535)); put(mdl,dst+8,colour(a)); put(mdl,dst+10,colour(b));
        uint32_t bits=0;
        for (int i=0;i<16;i++) {
            int best=INT32_MAX,slot=0;
            for (int j=0;j<4;j++) {
                int distance=0,weight=j==0?3:j==1?0:j==2?2:1;
                for (int c=0;c<3;c++) {
                    int d=rgb[i][c]-(weight*rgb[a][c]+(3-weight)*rgb[b][c])/3;
                    distance+=d*d;
                }
                if (distance<best) { best=distance; slot=j; }
            }
            bits|=uint32_t(slot)<<(2*i);
        }
        put(mdl,dst+12,bits); dst+=16;
    }
}

inline bool convert(Bytes& mdl,const Bytes& src) {
    if (mdl.size()!=1543856 || src.size()<12 || get<uint32_t>(src,0)!=0x314d534a) return false;
    auto word=[&](size_t at){return get<uint32_t>(mdl,at);};
    if (word(4)!=257 || word(12)!=0x68bf0 || word(0x40)!=0xffff0003 || word(0x4c)!=41 ||
        word(0x60)!=31 || word(0x64)!=0x1bd0 || word(0xc0)!=7311 || word(0xc4)!=0x130e0 ||
        word(0xd0)!=0x3240 || word(0xf8d60)!=0x4d7 || word(0xf8de0+16)!=0x40000) return false;
    uint32_t nv=get<uint32_t>(src,4), ni=get<uint32_t>(src,8);
    if (nv<3 || nv>7311 || ni<6 || ni>18251 || ni%6 || src.size()!=12+nv*24+ni*2+1048576) return false;
    size_t indices=12+nv*24;
    for (unsigned i=0;i<ni;i++) if (get<uint16_t>(src,indices+i*2)>=nv) return false;
    // Use the opaque head part as a material template, with one local palette
    // for all joints. Keep weapon attachments and animation data untouched.
    constexpr uint16_t bones[]={1,3,15,28,34,35,27,33,40,5,14,26,4,13,25};
    constexpr size_t part=0x1c10;
    put(mdl,0x60,1u); put(mdl,0x68,0u);
    put(mdl,part+8,15u); put(mdl,part+16,0u); put(mdl,part+20,160u);
    put(mdl,part+116,0u); put(mdl,part+120,ni);
    std::memcpy(mdl.data()+part+128,bones,sizeof(bones));
    std::memcpy(mdl.data()+0x3280,src.data()+indices,ni*2);
    for (uint32_t i=0;i<nv;i++) {
        size_t p=12+i*24, dst=0x13120+i*48;
        float x=get<float>(src,p)*900,y=-(.5f+get<float>(src,p+4))*900,z=get<float>(src,p+8)*900;
        uint32_t j=get<uint32_t>(src,p+12);
        if (j>=15 || !std::isfinite(get<float>(src,p+16)) || !std::isfinite(get<float>(src,p+20))) return false;
        if (j>=3 && j<=8) {
            float sign=j<6?1.f:-1.f, along=x*sign-95, down=y+730;
            x=sign*(102+.35f*along-.937f*down); y=-730+.937f*along+.35f*down;
        }
        size_t m=0xf0+bones[j]*64;
        x-=get<float>(mdl,m+48); y-=get<float>(mdl,m+52); z-=get<float>(mdl,m+56);
        for (unsigned k=0;k<3;k++) {
            size_t row=m+16*k;
            float v=x*get<float>(mdl,row)+y*get<float>(mdl,row+4)+z*get<float>(mdl,row+8);
            if (!(std::abs(v)<2500)) return false;
            put(mdl,dst+4*k,v);
        }
        put(mdl,dst+12,1.f); put(mdl,dst+16,uint64_t(0)); put(mdl,dst+24,0u);
        // Preserve the packed native normal/tangent fields at +28 and +32.
        std::memcpy(mdl.data()+dst+36,src.data()+p+16,8); put(mdl,dst+44,j);
    }
    encode(src,indices+ni*2,mdl);
    return true;
}

inline void Jacket(const kernel::Disc& disc,const kernel::Disc::Entry& entry,uint64_t pos,void* out,uint32_t len) {
    // Retail James models all end in the same opaque 512x512 BC3 jacket.
    const char* path=nullptr;
    switch (entry.size) {
        case 1447792: path="data\\chr\\jms\\hhh_jms.mdl"; break;
        case 1527536: path="data\\chr\\jms\\hhl_jms.mdl"; break;
        case 1543856: path="data\\chr\\jms\\hll_jms.mdl"; break;
        case 1457008: path="data\\chr\\jms\\lll_jms.mdl"; break;
        default: return;
    }
    const uint64_t at=entry.size-0x40010u;
    uint64_t start=std::max(pos,at),end=std::min(pos+len,at+0x40000u);
    if (start>=end || disc.Find(path)!=&entry) return;
    static const Bytes jacket=[]() -> Bytes {
        std::ifstream file(storage::Paths().internal_dir/"sh2-jacket.bgra",std::ios::binary|std::ios::ate);
        if (!file || file.tellg()!=0x100000) return {};
        Bytes pixels(0x100000),texture(0x40000);
        file.seekg(0);
        if (!file.read(reinterpret_cast<char*>(pixels.data()),pixels.size())) return {};
        encode(pixels,0,texture,0);
        LOGI("studio: James jacket override ready");
        return texture;
    }();
    if (!jacket.empty()) std::memcpy(static_cast<uint8_t*>(out)+(start-pos),jacket.data()+(start-at),end-start);
}

inline bool Read(const kernel::Disc& disc,const kernel::Disc::Entry& entry,uint64_t pos,void* out,uint32_t len) {
    if (entry.size!=1543856 || pos>=entry.size || len>entry.size-pos) return false;
    static const auto* target=disc.Find("data\\chr\\jms\\hll_jms.mdl");
    if (&entry!=target) return false;
    static const Bytes replacement=[&]() -> Bytes {
        std::ifstream file(storage::Paths().internal_dir/"sh2-james.mod",std::ios::binary|std::ios::ate);
        if (!file) return {};
        auto size=file.tellg();
        if (size<1048576 || size>1300000) return {};
        Bytes src(static_cast<size_t>(size)),mdl(entry.size);
        file.seekg(0);
        if (!file.read(reinterpret_cast<char*>(src.data()),size) ||
            disc.Read(entry,0,mdl.data(),entry.size)!=entry.size || !convert(mdl,src)) {
            LOGI("studio: James overlay rejected; using original MDL"); return {};
        }
        LOGI("studio: James hll_jms.mdl overlay ready (%u vertices, %u triangles)",get<uint32_t>(src,4),get<uint32_t>(src,8)/6);
        return mdl;
    }();
    if (replacement.empty()) return false;
    std::memcpy(out,replacement.data()+pos,len); return true;
}
} // namespace br::james
